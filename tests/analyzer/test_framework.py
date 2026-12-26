"""Framework detection from the modules an agent imports."""

from __future__ import annotations

import ast

import pytest

from agentanvil.analyzer import Framework, analyze_agent, detect_framework
from agentanvil.analyzer.framework import imported_modules
from tests.analyzer.test_ast_walker import FIXTURES


def test_detect_framework_langchain() -> None:
    assert analyze_agent(FIXTURES / "langchain_agent").framework is Framework.LANGCHAIN


def test_detect_framework_langgraph_beats_langchain() -> None:
    assert analyze_agent(FIXTURES / "langgraph_agent").framework is Framework.LANGGRAPH


def test_detect_framework_raw_when_no_signature_matches() -> None:
    assert analyze_agent(FIXTURES / "raw_agent").framework is Framework.RAW


@pytest.mark.parametrize(
    ("modules", "framework"),
    [
        ({"crewai", "langchain"}, Framework.CREWAI),
        ({"autogen_agentchat", "crewai"}, Framework.AUTOGEN),
        ({"dspy", "langgraph"}, Framework.DSPY),
        ({"langchain_community"}, Framework.LANGCHAIN),
        ({"langchainx", "graph"}, Framework.RAW),
        (set(), Framework.RAW),
    ],
)
def test_the_highest_priority_framework_wins(modules: set[str], framework: Framework) -> None:
    assert detect_framework(modules) is framework


def test_imports_count_wherever_they_are_but_relative_ones_do_not() -> None:
    tree = ast.parse(
        "def build():\n"
        "    import langgraph.graph as g\n"
        "try:\n"
        "    from crewai import Agent\n"
        "except ImportError:\n"
        "    pass\n"
        "from .langchain import helpers\n"
    )
    assert imported_modules(tree) == {"langgraph", "crewai"}
