"""Read an agent's Python files as syntax trees, never importing or running them.

What can only be known by running the code, such as a prompt built at run time, is left out.
"""

from __future__ import annotations

import ast
import os
import string
from collections.abc import Iterator
from pathlib import Path

from agentanvil.analyzer._tools import extract_tools, text_of
from agentanvil.analyzer.framework import detect_framework, imported_modules
from agentanvil.analyzer.profile import AgentProfile, Prompt, Tool
from agentanvil.exceptions import AnalyzerError

SKIPPED_DIRS = frozenset({"venv", "site-packages", "node_modules", "__pycache__"})
PROMPT_SUFFIXES = ("_prompt", "_template", "_instructions")
PROMPT_NAMES = frozenset({"system_prompt", "instruction", "instructions"})
TEMPLATE_CLASSES = frozenset({"PromptTemplate", "ChatPromptTemplate"})


def analyze_agent(path: str | Path) -> AgentProfile:
    """The profile of the agent at ``path``, a directory or a single Python file."""
    root = Path(path)
    if not root.exists():
        raise AnalyzerError(f"no agent at {str(root)!r}")
    modules: set[str] = set()
    prompts: list[Prompt] = []
    tools: list[Tool] = []
    entry: str | None = None
    for file in python_files(root):
        tree = _parse(file)
        if tree is None:
            continue
        source = file.name if root.is_file() else file.relative_to(root).as_posix()
        modules |= imported_modules(tree)
        prompts += extract_prompts(tree, source)
        tools += extract_tools(tree, source)
        entry = entry or _entry_point(tree, source)
    framework = detect_framework(modules)
    return AgentProfile(
        agent_path=str(path), framework=framework, prompts=prompts, tools=tools, entry_point=entry
    )


def python_files(root: Path) -> Iterator[Path]:
    """The ``.py`` files under ``root`` in a stable order, without virtualenvs or hidden folders."""
    if root.is_file():
        yield from [root] if root.suffix == ".py" else []
        return
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIPPED_DIRS and not d.startswith("."))
        for name in sorted(files):
            file = Path(folder, name)
            if name.endswith(".py") and not file.is_symlink():
                yield file


def extract_prompts(tree: ast.AST, source: str) -> list[Prompt]:
    """Prompt templates, and text constants whose name says they are a prompt."""
    found: dict[int, Prompt] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            name = next((n for n in map(_target_name, targets) if n), None)
            text = _templatetext_of(node.value)
            if text is None and _is_prompt_name(name):
                text = text_of(node.value)
            if text and name and node.value.lineno not in found:
                found[node.value.lineno] = _prompt(source, node.value.lineno, name, text)
        elif isinstance(node, ast.Call) and (text := _templatetext_of(node)):
            found.setdefault(node.lineno, _prompt(source, node.lineno, None, text))
    return [found[line] for line in sorted(found)]


def _parse(file: Path) -> ast.Module | None:
    try:
        return ast.parse(file.read_bytes().decode("utf-8"), filename=str(file))
    except (SyntaxError, ValueError, UnicodeDecodeError, RecursionError, OSError):
        return None


def _prompt(source: str, line: int, name: str | None, text: str) -> Prompt:
    return Prompt(
        source_file=source, source_line=line, name=name, text=text, template_vars=_fields(text)
    )


def _fields(text: str) -> list[str]:
    try:
        parsed = [field for _, field, _, _ in string.Formatter().parse(text) if field]
    except ValueError:
        return []
    names = (f.split(".")[0].split("[")[0] for f in parsed)
    return list(dict.fromkeys(n for n in names if n and not n.isdigit()))


def _target_name(target: ast.expr) -> str | None:
    if isinstance(target, ast.Name):
        return target.id
    return target.attr if isinstance(target, ast.Attribute) else None


def _is_prompt_name(name: str | None) -> bool:
    lowered = (name or "").lower()
    return lowered in PROMPT_NAMES or lowered.endswith(PROMPT_SUFFIXES)


def _templatetext_of(node: ast.expr) -> str | None:
    """The template of a ``PromptTemplate(...)`` or ``*PromptTemplate.from_template(...)`` call."""
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    direct = isinstance(func, ast.Name) and func.id in TEMPLATE_CLASSES
    factory = (
        isinstance(func, ast.Attribute)
        and func.attr == "from_template"
        and isinstance(func.value, ast.Name)
        and func.value.id in TEMPLATE_CLASSES
    )
    if not (direct or factory):
        return None
    keyword = next((k.value for k in node.keywords if k.arg == "template"), None)
    return text_of(node.args[0] if node.args else keyword)


def _entry_point(tree: ast.Module, source: str) -> str | None:
    """``source:main`` when the module defines ``main`` and runs as a script."""
    has_main = any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)
    runs = any(isinstance(n, ast.If) and _is_main_guard(n.test) for n in tree.body)
    return f"{source}:main" if has_main and runs else None


def _is_main_guard(test: ast.expr) -> bool:
    if not (isinstance(test, ast.Compare) and len(test.comparators) == 1):
        return False
    sides = {ast.unparse(test.left), ast.unparse(test.comparators[0])}
    return isinstance(test.ops[0], ast.Eq) and sides == {"__name__", "'__main__'"}
