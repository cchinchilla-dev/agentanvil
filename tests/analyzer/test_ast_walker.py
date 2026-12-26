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
        ("alias = system_prompt = 'Hi {q}'\n", [(1, "system_prompt", "Hi {q}", ["q"])]),
        (
            "price_prompt = '{amount:{width}.{precision}f}'\n",
            [
                (
                    1,
                    "price_prompt",
                    "{amount:{width}.{precision}f}",
                    ["amount", "width", "precision"],
                )
            ],
        ),
        (
            "t = [PromptTemplate.from_template('{a}'), PromptTemplate.from_template('{b}')]\n",
            [(1, None, "{a}", ["a"]), (1, None, "{b}", ["b"])],
        ),
        (
            "j = PromptTemplate(template='Hi {{ name }}', template_format='jinja2')\n",
            [(1, "j", "Hi {{ name }}", ["name"])],
        ),
    ],
    ids=[
        "class attribute",
        "instance attribute",
        "annotated",
        "unbalanced braces",
        "not prompts",
        "chained assignment",
        "nested format spec",
        "two on one line",
        "jinja2 format",
    ],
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
        "StructuredTool.from_function(run, None, 'lookup', 'Look it up')\n"
        "StructuredTool.from_function(func=None, coroutine=self.fetch, description='Fetch')\n"
        "class Agent:\n"
        "    @x.tool\n"
        "    async def plan(me, steps: list[str], *, notes: dict | None = None,\n"
        "                   depth: Custom): ...\n"
    )
    search, lookup, fetch, plan = extract_tools(ast.parse(code), "agent.py")
    assert [(t.name, t.description) for t in (search, lookup, fetch)] == [
        ("search", "Search the web"),
        ("lookup", "Look it up"),
        ("fetch", "Fetch"),
    ]
    assert plan.parameters == {
        "type": "object",
        "properties": {"steps": {"type": "array"}, "notes": {}, "depth": {}},
        "required": ["steps", "depth"],
    }


def test_only_a_method_drops_its_first_argument() -> None:
    code = (
        "@tool\ndef free(self: str, cls: int): ...\n"
        "class A:\n"
        "    @staticmethod\n    @tool\n    def fixed(self: str): ...\n"
        "    @tool\n    def bound(self, cls: int): ...\n"
    )
    found = extract_tools(ast.parse(code), "agent.py")
    assert [(t.name, t.parameters and t.parameters["required"]) for t in found] == [
        ("free", ["self", "cls"]),
        ("fixed", ["self"]),
        ("bound", ["cls"]),
    ]


def test_parameters_a_tool_cannot_hold_are_dropped_but_the_tool_is_kept() -> None:
    code = "{'name': 'lookup', 'parameters': {1: 'x'}}\n{'name': 7, 'parameters': {}}\n"
    found = extract_tools(ast.parse(code), "agent.py")
    assert [(t.name, t.parameters) for t in found] == [("lookup", None)]


def test_the_entry_point_needs_main_and_a_main_guard_that_uses_it(tmp_path: Path) -> None:
    assert analyze_agent(FIXTURES / "langchain_agent").entry_point == "agent.py:main"
    guards = "if DEBUG: main()\nif __name__ == 'other': main()\nif __name__ == '__main__': run()\n"
    deep = "if " + "+".join(["0"] * 2000) + " == 0: main()\n"
    (tmp_path / "a.py").write_text("def main(): ...\n" + guards + deep)
    (tmp_path / "b.py").write_text("if '__main__' == __name__:\n    main()\n")
    assert analyze_agent(tmp_path).entry_point is None


def test_the_first_entry_point_by_full_path_wins_and_may_be_async(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "z.py").write_text("def main(): ...\nif __name__ == '__main__': main()\n")
    async_main = "async def main(): ...\nif '__main__' == __name__: anyio.run(main)\n"
    (tmp_path / "pkg" / "cli.py").write_text(async_main)
    assert analyze_agent(tmp_path).entry_point == "pkg/cli.py:main"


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


def test_a_linked_path_is_an_analyzer_error(tmp_path: Path) -> None:
    (tmp_path / "link").symlink_to(FIXTURES / "raw_agent")
    with pytest.raises(AnalyzerError, match="symbolic link"):
        analyze_agent(tmp_path / "link")


def test_a_byte_order_mark_does_not_hide_a_file(tmp_path: Path) -> None:
    (tmp_path / "agent.py").write_bytes(b"\xef\xbb\xbfX_PROMPT = 'kept'\n")
    assert [p.text for p in analyze_agent(tmp_path).prompts] == ["kept"]


def test_jinja_template_files_are_prompts(tmp_path: Path) -> None:
    (tmp_path / "templates").mkdir()
    (tmp_path / ".venv").mkdir()
    jinja = "Answer {{ question }}{% for d in docs %} {{ d.text }}{% endfor %}"
    (tmp_path / "templates" / "system.j2").write_text(jinja)
    (tmp_path / "templates" / "broken.jinja").write_text("{% for %}")
    (tmp_path / "templates" / "empty.jinja2").write_text("  ")
    (tmp_path / "templates" / "latin.j2").write_bytes(b"\xe9")
    (tmp_path / ".venv" / "dep.j2").write_text("{{ hidden }}")
    profile = analyze_agent(tmp_path)
    assert [(p.source_file, p.name, p.template_vars) for p in profile.prompts] == [
        ("templates/broken.jinja", "broken", []),
        ("templates/system.j2", "system", ["docs", "question"]),
    ]
    assert analyze_agent(tmp_path / "templates" / "system.j2").prompts[0].source_file == "system.j2"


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
