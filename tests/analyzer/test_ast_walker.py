"""Prompts, tools and the entry point, read from an agent's code without running it."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from agentanvil.analyzer import AgentProfile, analyze_agent, extract_prompts, extract_tools
from agentanvil.exceptions import AgentAnvilError, AnalyzerError

FIXTURES = Path(__file__).parent / "fixtures"


def prompts_of(code: str) -> list[tuple[int, str | None, str, list[str]]]:
    found = extract_prompts(ast.parse(code), "agent.py")
    return [(p.source_line, p.name, p.text, p.template_vars) for p in found]


def test_extract_prompts_from_langchain_agent() -> None:
    profile = analyze_agent(FIXTURES / "langchain_agent")
    assert [(p.name, p.template_vars) for p in profile.prompts] == [
        ("SYSTEM_PROMPT", ["language"]),
        ("summary_template", ["order_id", "customer"]),
        ("answer", ["question"]),
    ]
    assert profile.prompts[0].text.startswith("You are a support agent")
    assert {p.source_file for p in profile.prompts} == {"agent.py"}


def test_extract_tools_from_langchain_agent() -> None:
    tools = analyze_agent(FIXTURES / "langchain_agent").tools
    assert [(t.name, t.description) for t in tools] == [
        ("lookup_order", "Look an order up by its id."),
        ("refund_order", "Refund part or all of an order."),
        ("escalate", "Hand the case to a person."),
        ("_notify", "Send the customer a message."),
    ]
    assert tools[0].parameters == {
        "type": "object",
        "properties": {"order_id": {"type": "string"}, "include_items": {"type": "boolean"}},
        "required": ["order_id"],
    }
    assert tools[2].parameters is None


def test_extract_prompts_from_raw_python_agent() -> None:
    profile = analyze_agent(FIXTURES / "raw_agent")
    assert [(p.name, p.source_line) for p in profile.prompts] == [("INSTRUCTIONS", 8)]


def test_function_calling_schemas_written_as_dicts_are_tools() -> None:
    raw = analyze_agent(FIXTURES / "raw_agent").tools
    graph = analyze_agent(FIXTURES / "langgraph_agent").tools
    assert [(t.name, t.description) for t in raw + graph] == [
        ("open_ticket", "Open a ticket in the help desk."),
        ("get_weather", "The weather in a city."),
    ]
    assert graph[0].parameters == {
        "type": "object",
        "properties": {"city": {"type": "string"}},
    }


def test_extract_prompts_deduplicated_by_source_position() -> None:
    code = 'qa_prompt = PromptTemplate(template="Answer {q}")\nPromptTemplate("Unnamed {x}")\n'
    assert prompts_of(code) == [
        (1, "qa_prompt", "Answer {q}", ["q"]),
        (2, None, "Unnamed {x}", ["x"]),
    ]


@pytest.mark.parametrize(
    ("code", "found"),
    [
        ("class A:\n    instructions = 'Be brief'\n", [(2, "instructions", "Be brief", [])]),
        ("self.system_prompt = 'Hi {name}'\n", [(1, "system_prompt", "Hi {name}", ["name"])]),
        (
            "QA_TEMPLATE: str = 'Use {ctx.text} and {0}'\n",
            [(1, "QA_TEMPLATE", "Use {ctx.text} and {0}", ["ctx"])],
        ),
        ("bad_prompt = 'unbalanced {'\n", [(1, "bad_prompt", "unbalanced {", [])]),
        ("title = 'Not a prompt'\nempty_prompt = '  '\nn_prompt = 3\n", []),
    ],
    ids=["class attribute", "instance attribute", "annotated", "unbalanced braces", "not prompts"],
)
def test_prompt_names_and_their_fields(
    code: str, found: list[tuple[int, str | None, str, list[str]]]
) -> None:
    assert prompts_of(code) == found


def test_tool_shapes_it_does_not_recognise_are_left_out() -> None:
    code = (
        "@other\ndef f(x): ...\n"
        "Tool(func=None)\n"
        "Helper.from_function(func=g)\n"
        "{'name': 'no_parameters'}\n"
        "{'type': 'function', 'function': {'name': name_var}}\n"
        "{'name': 'ok', 'parameters': {}, 'description': 3}\n"
    )
    tools = extract_tools(ast.parse(code), "agent.py")
    assert [(t.name, t.description) for t in tools] == [("ok", None)]


def test_positional_tool_arguments_and_schema_types() -> None:
    code = (
        "Tool('search', run, 'Search the web')\n"
        "@x.tool\n"
        "async def plan(self, steps: list[str], *, notes: dict | None = None, depth: Custom): ...\n"
    )
    first, second = extract_tools(ast.parse(code), "agent.py")
    assert (first.name, first.description) == ("search", "Search the web")
    assert second.parameters == {
        "type": "object",
        "properties": {"steps": {"type": "array"}, "notes": {}, "depth": {}},
        "required": ["steps", "depth"],
    }


def test_the_entry_point_needs_main_and_a_main_guard(tmp_path: Path) -> None:
    assert analyze_agent(FIXTURES / "langchain_agent").entry_point == "agent.py:main"
    guards = "if DEBUG: main()\nif __name__ == 'other': main()\n"
    (tmp_path / "a.py").write_text("def main(): ...\n" + guards)
    (tmp_path / "b.py").write_text("if '__main__' == __name__:\n    run()\n")
    assert analyze_agent(tmp_path).entry_point is None


def test_the_walk_skips_virtualenvs_hidden_folders_links_and_unreadable_files(
    tmp_path: Path,
) -> None:
    for folder in (".venv/lib", "node_modules/x", "venv", "__pycache__"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "dep.py").write_text("import langchain\nX_PROMPT = 'hidden'\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "tools.py").write_text("import crewai\nA_PROMPT = 'kept'\n")
    (tmp_path / "broken.py").write_text("def (:\n")
    (tmp_path / "latin.py").write_bytes(b"B_PROMPT = '\xe9'\n")
    (tmp_path / "notes.txt").write_text("C_PROMPT = 'not python'\n")
    (tmp_path / "link.py").symlink_to(FIXTURES / "langchain_agent" / "agent.py")
    profile = analyze_agent(tmp_path)
    assert profile.framework == "crewai"
    assert [(p.source_file, p.text) for p in profile.prompts] == [("pkg/tools.py", "kept")]


def test_a_single_file_can_be_analyzed() -> None:
    profile = analyze_agent(str(FIXTURES / "raw_agent" / "agent.py"))
    assert profile.prompts[0].source_file == "agent.py"
    assert profile.agent_path.endswith("raw_agent/agent.py")


def test_a_missing_path_is_an_analyzer_error(tmp_path: Path) -> None:
    with pytest.raises(AnalyzerError, match="no agent at") as error:
        analyze_agent(tmp_path / "nowhere")
    assert isinstance(error.value, AgentAnvilError)


def test_a_file_that_is_not_python_gives_an_empty_profile(tmp_path: Path) -> None:
    (tmp_path / "agent.js").write_text("const SYSTEM_PROMPT = 'x'")
    profile = analyze_agent(tmp_path / "agent.js")
    assert (profile.framework, profile.prompts, profile.tools) == ("raw", [], [])


def test_agent_profile_round_trip() -> None:
    profile = analyze_agent(FIXTURES / "langchain_agent")
    assert AgentProfile.model_validate_json(profile.model_dump_json()) == profile
