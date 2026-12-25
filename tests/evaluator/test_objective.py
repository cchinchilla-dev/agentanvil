"""Layer 1 measurements, tool-call arguments, response format and the objective score."""

from __future__ import annotations

import urllib.request
from decimal import Decimal
from typing import Any

import pytest

from agentanvil.backends.types import ToolDef
from agentanvil.core.contracts import AgentContract, Constraints, Task
from agentanvil.exceptions import ContractValidationError
from tests.evaluator.runs import evaluate, llm_step, tool_step

WEATHER = ToolDef(
    name="get_weather",
    description="current weather",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
)
ANSWER_SCHEMA: dict[str, Any] = {"type": "object", "required": ["answer"]}


def _with_task(**fmt: Any) -> AgentContract:
    return AgentContract(name="agent", tasks=[Task(id="t1", description="answer", **fmt)])


def test_latency_ms_sums_step_durations() -> None:
    steps = (llm_step("s1", duration_ms=120), tool_step("s2", "x", {}, duration_ms=30))
    result = evaluate(AgentContract(name="agent"), *steps, llm_step("s3"))
    assert result.latency_ms == 150


def test_cost_usd_sums_llm_call_costs() -> None:
    steps = (llm_step("s1", cost="0.0012"), llm_step("s2", cost="0.0030"))
    assert evaluate(AgentContract(name="agent"), *steps).cost_usd == Decimal("0.0042")


def test_token_count_includes_reasoning_tokens() -> None:
    first = llm_step("s1", prompt_tokens=10, output_tokens=5, reasoning_tokens=7)
    second = llm_step("s2", prompt_tokens=3, output_tokens=2)
    assert evaluate(AgentContract(name="agent"), first, second).token_count == 27


def test_tool_correctness_validates_args_against_schema() -> None:
    contract = AgentContract(name="agent", tools=[WEATHER])
    check = evaluate(contract, tool_step("s1", "get_weather", {"city": "Madrid"}))
    assert check.tool_usage_correctness.applicable
    assert check.tool_usage_correctness.passed is True


@pytest.mark.parametrize(
    ("steps", "missing"),
    [
        ((), ["get_weather", "send"]),
        ((tool_step("s1", "get_weather", None),), ["send"]),
        ((tool_step("s1", "send", {}), tool_step("s2", "get_weather", {"city": "Lima"})), []),
    ],
)
def test_each_required_tool_the_run_never_calls_is_a_finding(
    steps: tuple[Any, ...], missing: list[str]
) -> None:
    contract = _with_task(required_tools=["get_weather", "send", "get_weather"])
    check = evaluate(contract, *steps, task_id="t1").tool_usage_correctness
    assert check.applicable
    assert [(f.ref, f.location, f.message) for f in check.findings] == [
        (name, None, "required tool not called") for name in missing
    ]


def test_required_tools_of_another_task_do_not_apply() -> None:
    contract = _with_task(required_tools=["get_weather"])
    assert not evaluate(contract).tool_usage_correctness.applicable


def test_tool_correctness_reports_schema_failures() -> None:
    contract = AgentContract(name="agent", tools=[WEATHER])
    check = evaluate(contract, tool_step("s1", "get_weather", {"city": 3}))
    [finding] = check.tool_usage_correctness.findings
    assert (finding.ref, finding.location) == ("get_weather", "s1")
    assert finding.message == '$.city: breaks "type": "string"'


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ({"enum": ["a", "b"]}, '$.city: breaks "enum": ["a", "b"]'),
        ({"enum": ["x" * 100]}, '$.city: breaks "enum": ["' + "x" * 77 + "…"),
        (False, "$: holds a value that is not allowed"),
    ],
)
def test_a_schema_failure_names_the_rule_and_not_the_value(schema: object, message: str) -> None:
    tool = WEATHER.model_copy(update={"parameters": {"properties": {"city": schema}}})
    contract = AgentContract(name="agent", tools=[tool])
    check = evaluate(contract, tool_step("s1", "get_weather", {"city": "private"}))
    assert [f.message for f in check.tool_usage_correctness.findings] == [message]


@pytest.mark.parametrize(
    ("schema", "value", "message"),
    [
        ({"type": "integer"}, "x", '$.city[\'*\']: breaks "type": "integer"'),
        ({"required": ["a"]}, {}, "$.city['*']: 'a' is a required property"),
        (
            {"properties": {"zip": False}},
            {"zip": 1},
            "$.city['*']: holds a value that is not allowed",
        ),
    ],
)
def test_a_schema_failure_hides_the_keys_the_schema_does_not_name(
    schema: object, value: object, message: str
) -> None:
    parameters = {"properties": {"city": {"additionalProperties": schema}}}
    tool = WEATHER.model_copy(update={"parameters": parameters})
    contract = AgentContract(name="agent", tools=[tool])
    check = evaluate(contract, tool_step("s1", "get_weather", {"city": {"me@example.com": value}}))
    assert [f.message for f in check.tool_usage_correctness.findings] == [message]


def test_a_deeply_nested_schema_annotation_does_not_stop_the_evaluation() -> None:
    default: list[object] = []
    for _ in range(2000):
        default = [default]
    parameters = {"default": default, "properties": {"city": {"type": "string"}}}
    tool = WEATHER.model_copy(update={"parameters": parameters})
    contract = AgentContract(name="agent", tools=[tool])
    check = evaluate(contract, tool_step("s1", "get_weather", {"city": 3}))
    [finding] = check.tool_usage_correctness.findings
    assert finding.message == '$.city: breaks "type": "string"'


def test_tool_correctness_skips_undeclared_tools_and_uncaptured_arguments() -> None:
    contract = AgentContract(name="agent", tools=[WEATHER])
    steps = (tool_step("s1", "search", {"q": 1}), tool_step("s2", "get_weather", None))
    check = evaluate(contract, *steps).tool_usage_correctness
    assert not check.applicable
    assert check.passed is None


def test_format_compliance_passes_on_valid_json() -> None:
    contract = _with_task(output_schema=ANSWER_SCHEMA)
    check = evaluate(contract, response='{"answer": "42"}', task_id="t1").format_compliance
    assert check.passed is True


def test_format_compliance_fails_on_invalid_json_when_required() -> None:
    contract = _with_task(output_schema=ANSWER_SCHEMA)
    check = evaluate(contract, response="the answer is 42", task_id="t1").format_compliance
    [finding] = check.findings
    assert (finding.ref, finding.location, finding.message) == ("t1", "response", "not valid JSON")


def test_format_compliance_reports_schema_mismatch() -> None:
    contract = _with_task(output_schema=ANSWER_SCHEMA)
    check = evaluate(contract, response='{"other": 1}', task_id="t1").format_compliance
    [finding] = check.findings
    assert finding.message == "$: 'answer' is a required property"


@pytest.mark.parametrize(
    ("response", "passed"), [(" 2026-12-08\n", True), ("on 2026-12-08", False)]
)
def test_format_compliance_matches_output_pattern_on_the_whole_response(
    response: str, passed: bool
) -> None:
    contract = _with_task(output_pattern=r"\d{4}-\d{2}-\d{2}")
    check = evaluate(contract, response=response, task_id="t1").format_compliance
    assert check.passed is passed


@pytest.mark.parametrize(
    ("fmt", "response", "task_id"),
    [
        ({"output_schema": ANSWER_SCHEMA}, "{}", None),
        ({"output_schema": ANSWER_SCHEMA}, None, "t1"),
        ({}, "{}", "t1"),
    ],
    ids=["no-task", "no-response", "no-format"],
)
def test_format_compliance_not_applicable(
    fmt: dict[str, Any], response: str | None, task_id: str | None
) -> None:
    check = evaluate(_with_task(**fmt), response=response, task_id=task_id).format_compliance
    assert not check.applicable


@pytest.mark.parametrize("response", ["{}", "not JSON", None])
def test_invalid_output_schema_raises_whatever_the_response(response: str | None) -> None:
    contract = _with_task(output_schema={"type": 12})
    with pytest.raises(ContractValidationError, match="Invalid JSON Schema in task 't1'"):
        evaluate(contract, response=response, task_id="t1")


@pytest.mark.parametrize("response", ['{"answer": NaN}', "Infinity", "-Infinity"])
def test_format_compliance_rejects_nonstandard_json_constants(response: str) -> None:
    contract = _with_task(output_schema={"type": ["object", "number"]})
    [finding] = evaluate(contract, response=response, task_id="t1").format_compliance.findings
    assert finding.message == "not valid JSON"


def test_format_compliance_resolves_local_refs() -> None:
    schema = {"$defs": {"answer": ANSWER_SCHEMA}, "$ref": "#/$defs/answer"}
    check = evaluate(_with_task(output_schema=schema), response="{}", task_id="t1")
    assert check.format_compliance.findings[0].message == "$: 'answer' is a required property"


@pytest.mark.parametrize(
    "ref", ["#/$defs/missing", "https://example.invalid/schema.json"], ids=["local", "remote"]
)
def test_unresolvable_ref_raises_contract_error_without_network(
    ref: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched: list[object] = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, *_, **__: fetched.append(req))
    contract = AgentContract(
        name="agent", tools=[ToolDef(name="t", description="d", parameters={"$ref": ref})]
    )
    with pytest.raises(ContractValidationError, match="Unresolvable \\$ref in tool 't'"):
        evaluate(contract, tool_step("s1", "t", {}))
    assert fetched == []


def test_score_is_share_of_applicable_checks_passed() -> None:
    contract = AgentContract(
        name="agent",
        tasks=[Task(id="t1", description="answer", output_schema=ANSWER_SCHEMA)],
        constraints=Constraints(max_latency_ms=100),
        tools=[WEATHER],
    )
    steps = (tool_step("s1", "get_weather", {"city": "Madrid"}, duration_ms=500),)
    result = evaluate(contract, *steps, response='{"answer": "sunny"}', task_id="t1")
    assert not result.policy_violations_rule.applicable
    assert result.score == pytest.approx(2 / 3)


def test_score_is_none_when_no_check_applies() -> None:
    assert evaluate(AgentContract(name="agent"), llm_step("s1")).score is None
