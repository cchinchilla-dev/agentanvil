"""The framework an agent is built with, from the modules its code imports."""

from __future__ import annotations

import ast
from collections.abc import Iterable

from agentanvil.analyzer.profile import Framework

# Highest priority first, as in #5: a framework that builds on another (LangGraph on LangChain)
# comes before it.
SIGNATURES: list[tuple[Framework, tuple[str, ...]]] = [
    (Framework.DSPY, ("dspy",)),
    (Framework.AUTOGEN, ("autogen", "pyautogen", "autogen_agentchat", "autogen_core")),
    (Framework.CREWAI, ("crewai",)),
    (Framework.LANGGRAPH, ("langgraph",)),
    (
        Framework.LANGCHAIN,
        ("langchain", "langchain_core", "langchain_community", "langchain_openai"),
    ),
]


def imported_modules(tree: ast.AST) -> set[str]:
    """The top-level package of every absolute import in ``tree``, wherever it appears."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    return found


def detect_framework(modules: Iterable[str]) -> Framework:
    """The highest-priority framework whose packages are imported; `Framework.RAW` if none."""
    imported = set(modules)
    for framework, packages in SIGNATURES:
        if imported.intersection(packages):
            return framework
    return Framework.RAW
