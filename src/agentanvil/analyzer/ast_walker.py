"""Read an agent's Python files as syntax trees, never importing or running them.

What can only be known by running the code, such as a prompt built at run time, is left out.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

from agentanvil.analyzer._templates import TEMPLATE_SUFFIXES, template_file, template_vars
from agentanvil.analyzer._tools import extract_tools, text_of
from agentanvil.analyzer.framework import detect_framework, imported_modules
from agentanvil.analyzer.profile import AgentProfile, Prompt, Tool
from agentanvil.exceptions import AnalyzerError

SKIPPED_DIRS = frozenset({"venv", "site-packages", "node_modules", "__pycache__"})
PROMPT_SUFFIXES = ("_prompt", "_template", "_instructions")
PROMPT_NAMES = frozenset({"system_prompt", "instruction", "instructions"})
TEMPLATE_CLASSES = frozenset({"PromptTemplate", "ChatPromptTemplate"})


def analyze_agent(path: str | Path) -> AgentProfile:
    """The profile of the agent at ``path``: a directory, a Python file or a Jinja template."""
    root = Path(path)
    if root.is_symlink():
        raise AnalyzerError(f"{str(root)!r} is a symbolic link; pass the path it points to")
    if not root.exists():
        raise AnalyzerError(f"no agent at {str(root)!r}")
    modules: set[str] = set()
    prompts: list[Prompt] = []
    tools: list[Tool] = []
    entry: str | None = None
    for source, file in agent_files(root):
        if file.suffix in TEMPLATE_SUFFIXES:
            prompts += [p] if (p := template_file(file, source)) else []
            continue
        tree = _parse(file)
        if tree is None:
            continue
        modules |= imported_modules(tree)
        prompts += extract_prompts(tree, source)
        tools += extract_tools(tree, source)
        entry = entry or _entry_point(tree, source)
    framework = detect_framework(modules)
    return AgentProfile(
        agent_path=str(path), framework=framework, prompts=prompts, tools=tools, entry_point=entry
    )


def agent_files(root: Path) -> list[tuple[str, Path]]:
    """Python and Jinja files under ``root`` by relative path, without links or dependencies."""
    suffixes = (".py", *TEMPLATE_SUFFIXES)
    if root.is_file():
        return [(root.name, root)] if root.suffix in suffixes else []
    found: list[tuple[str, Path]] = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIPPED_DIRS and not d.startswith(".")]
        for name in files:
            file = Path(folder, name)
            if file.suffix in suffixes and not file.is_symlink():
                found.append((file.relative_to(root).as_posix(), file))
    return sorted(found)


def extract_prompts(tree: ast.AST, source: str) -> list[Prompt]:
    """Prompt templates, and text constants whose name says they are a prompt."""
    found: dict[tuple[int, int], Prompt] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [n for n in map(_target_name, targets) if n]
            template = _template(node.value)
            if template is None:
                name = next((n for n in names if _is_prompt_name(n)), None)
                text = text_of(node.value)
                template = (text, False) if text and name else None
            else:
                name = names[0] if names else None
            where = (node.value.lineno, node.value.col_offset)
            if template and name and where not in found:
                found[where] = _prompt(source, where[0], name, *template)
        elif isinstance(node, ast.Call) and (template := _template(node)):
            found.setdefault(
                (node.lineno, node.col_offset), _prompt(source, node.lineno, None, *template)
            )
    return [found[where] for where in sorted(found)]


def _parse(file: Path) -> ast.Module | None:
    try:
        return ast.parse(file.read_bytes().decode("utf-8-sig"), filename=str(file))
    except (SyntaxError, ValueError, UnicodeDecodeError, RecursionError, OSError):
        return None


def _prompt(source: str, line: int, name: str | None, text: str, jinja: bool) -> Prompt:
    fields = template_vars(text, jinja=jinja)
    return Prompt(source_file=source, source_line=line, name=name, text=text, template_vars=fields)


def _target_name(target: ast.expr) -> str | None:
    if isinstance(target, ast.Name):
        return target.id
    return target.attr if isinstance(target, ast.Attribute) else None


def _is_prompt_name(name: str | None) -> bool:
    lowered = (name or "").lower()
    return lowered in PROMPT_NAMES or lowered.endswith(PROMPT_SUFFIXES)


def _template(node: ast.expr) -> tuple[str, bool] | None:
    """The template of a ``PromptTemplate(...)`` or ``from_template`` call, and if it is Jinja."""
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
    keywords = {k.arg: k.value for k in node.keywords if k.arg}
    text = text_of(node.args[0] if node.args else keywords.get("template"))
    jinja = text_of(keywords.get("template_format")) == "jinja2"
    return (text, jinja) if text else None


def _entry_point(tree: ast.Module, source: str) -> str | None:
    """``source:main`` when the module defines ``main`` and uses it under the main guard."""
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    has_main = any(isinstance(n, functions) and n.name == "main" for n in tree.body)
    runs = any(
        isinstance(n, ast.If) and _is_main_guard(n.test) and _uses_main(n.body) for n in tree.body
    )
    return f"{source}:main" if has_main and runs else None


def _is_main_guard(test: ast.expr) -> bool:
    """``__name__ == "__main__"``, either way round, read from the nodes without unparsing them."""
    if not (
        isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
    ):
        return False
    sides = [test.left, test.comparators[0]]
    name = any(isinstance(s, ast.Name) and s.id == "__name__" for s in sides)
    main = any(isinstance(s, ast.Constant) and s.value == "__main__" for s in sides)
    return name and main


def _uses_main(body: list[ast.stmt]) -> bool:
    return any(isinstance(n, ast.Name) and n.id == "main" for stmt in body for n in ast.walk(stmt))
