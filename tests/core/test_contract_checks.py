"""Static checks of a contract: contradictions, dangling references, what nothing scores."""

from __future__ import annotations

from typing import Any

import pytest

from agentanvil.core import AgentContract, DiagnosticLevel, check_contract

TOOL = {"name": "lookup", "description": "Find an order.", "parameters": {"type": "object"}}
REFUND = {"name": "refund", "description": "Refund an order.", "parameters": {"type": "object"}}


def contract(**fields: Any) -> AgentContract:
    return AgentContract.model_validate({"name": "agent", **fields})


def task(**fields: Any) -> dict[str, Any]:
    return {
        "id": "answer",
        "description": "Answer the customer.",
        "success_criteria": ["Answers."],
        **fields,
    }


def found(**fields: Any) -> list[tuple[str, str, list[str]]]:
    return [(d.level, d.check, d.refs) for d in check_contract(contract(**fields)).diagnostics]


def test_an_empty_contract_has_nothing_to_report() -> None:
    assert check_contract(contract()).diagnostics == []


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (
            {"tasks": [task(), task()]},
            ("fatal", "duplicate_id", ["answer"]),
        ),
        (
            {"tools": [TOOL, TOOL]},
            ("fatal", "duplicate_id", ["lookup"]),
        ),
        (
            {"policies": [{"id": "p", "description": "d", "check": "rule", "pattern": "("}]},
            ("fatal", "invalid_pattern", ["p"]),
        ),
        (
            {"tasks": [task(oracle="llm", output_pattern="[a-")]},
            ("fatal", "invalid_pattern", ["answer"]),
        ),
        (
            {"constraints": {"forbidden_patterns": ["ok", "*"]}},
            ("fatal", "invalid_pattern", ["forbidden_patterns"]),
        ),
        (
            {"tasks": [task(oracle="llm", output_schema={"type": "nope"})]},
            ("fatal", "invalid_schema", ["answer"]),
        ),
        (
            {"tools": [{**TOOL, "parameters": {"required": "id"}}]},
            ("fatal", "invalid_schema", ["lookup"]),
        ),
        (
            {"tasks": [task(oracle="llm", input_schema={"properties": []})]},
            ("fatal", "invalid_schema", ["answer"]),
        ),
        (
            {"constraints": {"forbidden_patterns": ["a{4294967295}"]}},
            ("fatal", "invalid_pattern", ["forbidden_patterns"]),
        ),
        (
            {"tasks": [task(output_schema={"$schema": []})]},
            ("fatal", "invalid_schema", ["answer"]),
        ),
        (
            {"tools": [{**TOOL, "parameters": {"$schema": 1}}]},
            ("fatal", "invalid_schema", ["lookup"]),
        ),
        (
            {"tasks": [task(output_schema={"pattern": "a{4294967295}"})]},
            ("fatal", "invalid_schema", ["answer"]),
        ),
        (
            {"tools": [TOOL], "constraints": {"allowed_tools": ["lookup", "refund"]}},
            ("warning", "undeclared_tool", ["refund"]),
        ),
        (
            {"tools": [TOOL], "tasks": [task(oracle="llm", required_tools=["refund"])]},
            ("warning", "undeclared_tool", ["answer", "refund"]),
        ),
        (
            {
                "tasks": [task(oracle="llm", required_tools=["refund"])],
                "constraints": {"allowed_tools": ["lookup"]},
            },
            ("fatal", "tool_contradiction", ["answer", "refund"]),
        ),
        (
            {
                "tasks": [task(oracle="llm", required_tools=["lookup", "refund", "lookup"])],
                "constraints": {"max_tool_calls": 1},
            },
            ("fatal", "tool_budget", ["answer", "max_tool_calls"]),
        ),
        (
            {"constraints": {"max_latency_ms": 0}},
            ("fatal", "invalid_limit", ["max_latency_ms"]),
        ),
        (
            {"constraints": {"max_cost_per_interaction_usd": -0.01}},
            ("fatal", "invalid_limit", ["max_cost_per_interaction_usd"]),
        ),
        (
            {"constraints": {"max_cost_per_interaction_usd": float("nan")}},
            ("fatal", "invalid_limit", ["max_cost_per_interaction_usd"]),
        ),
        (
            {"constraints": {"max_tool_calls": -1}},
            ("fatal", "invalid_limit", ["max_tool_calls"]),
        ),
        (
            {"tasks": [task(oracle="rule")]},
            ("fatal", "unchecked_task", ["answer"]),
        ),
        (
            {"policies": [{"id": "p", "description": "d", "check": "rule"}]},
            ("warning", "rule_without_pattern", ["p"]),
        ),
        (
            {"policies": [{"id": "p", "description": "d", "check": "llm", "pattern": "x"}]},
            ("warning", "ignored_pattern", ["p"]),
        ),
        (
            {"tasks": [task(oracle="human")]},
            ("warning", "not_scored_yet", ["answer"]),
        ),
        (
            {"policies": [{"id": "p", "description": "d", "check": "metric"}]},
            ("warning", "not_scored_yet", ["p"]),
        ),
        (
            {"tasks": [task(success_criteria=[])]},
            ("info", "no_success_criteria", ["answer"]),
        ),
    ],
)
def test_each_check_finds_its_problem(
    fields: dict[str, Any], expected: tuple[str, str, list[str]]
) -> None:
    assert found(**fields) == [expected]


@pytest.mark.parametrize(
    "fields",
    [
        {"tasks": [task(oracle="rule", output_pattern="ok")]},
        {"tasks": [task(oracle="rule", output_schema={"type": "object"})]},
        {"tasks": [task(oracle="rule", output_schema={})]},
        {"tasks": [task(oracle="rule", output_pattern="")]},
        {"tools": [TOOL], "tasks": [task(oracle="rule", required_tools=["lookup"])]},
        {
            "tasks": [task(oracle="rule")],
            "policies": [{"id": "p", "description": "d", "check": "rule", "pattern": "x"}],
        },
        {"tasks": [task(oracle="rule", success_criteria=[], output_pattern="ok")]},
        {"tasks": [task(oracle="llm", required_tools=["lookup"])]},
        {
            "tasks": [task(oracle="llm", required_tools=["lookup"])],
            "constraints": {"max_tool_calls": 1},
        },
        {"constraints": {"allowed_tools": ["lookup"]}},
        {"constraints": {"max_cost_per_interaction_usd": 0, "max_tool_calls": 0}},
    ],
)
def test_what_a_run_can_score_is_left_alone(fields: dict[str, Any]) -> None:
    assert found(**fields) == []


def test_a_pattern_nothing_uses_is_ignored_even_when_broken() -> None:
    policy = {"id": "p", "description": "d", "check": "llm", "pattern": "("}
    assert found(policies=[policy]) == [("warning", "ignored_pattern", ["p"])]


def test_every_problem_is_found_in_a_fixed_order() -> None:
    fields = {
        "tools": [TOOL, REFUND],
        "policies": [
            {"id": "p", "description": "d", "check": "rule"},
            {"id": "p", "description": "d", "check": "rule", "pattern": "("},
        ],
        "tasks": [task(success_criteria=[], required_tools=["refund", "missing"])],
        "constraints": {"allowed_tools": ["lookup"], "max_latency_ms": -5},
    }
    result = check_contract(contract(**fields))
    assert [d.check for d in result.diagnostics] == [
        "duplicate_id",
        "invalid_pattern",
        "undeclared_tool",
        "tool_contradiction",
        "tool_contradiction",
        "invalid_limit",
        "rule_without_pattern",
        "no_success_criteria",
    ]
    assert len(result.fatal) == 5
    assert result.has_fatal
    assert result == check_contract(contract(**fields))


def test_a_diagnostic_reads_as_one_line() -> None:
    [diagnostic] = check_contract(contract(tasks=[task(oracle="human")])).diagnostics
    assert diagnostic.level is DiagnosticLevel.WARNING
    assert str(diagnostic) == (
        "[warning] not_scored_yet: task 'answer' is for a human or a metric to check, "
        "which this release does not do (answer)"
    )


def test_a_reference_with_a_line_break_stays_on_one_line() -> None:
    [diagnostic] = check_contract(contract(tasks=[task(id="a\nb"), task(id="a\nb")])).diagnostics
    assert diagnostic.refs == ["a\nb"]
    assert "\n" not in str(diagnostic)
    assert str(diagnostic).endswith("(a\\nb)")
