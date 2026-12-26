"""Static checks of a workflow: references, allowed steps and the least each limit needs."""

from __future__ import annotations

import sys
from decimal import Decimal
from importlib.util import find_spec
from typing import Any

import pytest
from pydantic import ValidationError

from agentanvil.core import AgentContract, check_contract
from agentanvil.pipeline import contract_hash

PLAN = {"id": "plan", "kind": "llm", "min_latency_ms": 400, "min_input_tokens": 1000}
LOOK = {"id": "look", "kind": "tool", "tool": "lookup", "min_latency_ms": 300}
PAY = {"id": "pay", "kind": "tool", "tool": "refund", "min_latency_ms": 900}
ANSWER = {"id": "answer", "kind": "llm", "min_latency_ms": 400, "min_input_tokens": 1500}
FLOW: dict[str, Any] = {
    "nodes": [PLAN, LOOK, PAY, ANSWER],
    "edges": [
        ["plan", "look"],
        ["look", "plan"],
        ["look", "answer"],
        ["plan", "pay"],
        ["pay", "answer"],
    ],
    "start": "plan",
    "end": ["answer"],
}
RATE = Decimal("0.000001")  # USD per input or output unit in these tests


def priced(input_tokens: int, output_tokens: int) -> Decimal:
    return (input_tokens + output_tokens) * RATE


def found(
    flow: dict[str, Any] | None = None, *, cost_fn: Any = None, **fields: Any
) -> list[tuple[str, str, list[str]]]:
    contract = AgentContract.model_validate({"name": "agent", "workflow": flow or FLOW, **fields})
    diagnostics = check_contract(contract, cost_fn=cost_fn).diagnostics
    return [(d.level, d.check, d.refs) for d in diagnostics]


def task(*tools: str) -> dict[str, Any]:
    return {"id": "t", "description": "d", "success_criteria": ["x"], "required_tools": list(tools)}


def test_a_contract_without_a_workflow_keeps_its_hash() -> None:
    contract = AgentContract(name="agent")
    assert check_contract(contract).diagnostics == []
    assert contract_hash(contract) == contract_hash(AgentContract.model_validate({"name": "agent"}))


def test_a_workflow_within_every_limit_has_nothing_to_report() -> None:
    limits = {"max_latency_ms": 5000, "max_tool_calls": 3, "max_cost_per_interaction_usd": 1}
    skipped = [] if find_spec("z3") else [("info", "joint_check_skipped", [])]
    assert found({**FLOW, "max_steps": 10}, cost_fn=priced, constraints=limits) == skipped


@pytest.mark.parametrize(
    ("flow", "refs"),
    [
        ({**FLOW, "nodes": [PLAN, PLAN, LOOK, PAY, ANSWER]}, ["plan"]),
        ({**FLOW, "start": "nowhere"}, ["nowhere"]),
        ({**FLOW, "end": ["answer", "gone"]}, ["gone"]),
        ({**FLOW, "edges": [*FLOW["edges"], ["pay", "x"]]}, ["x"]),
        ({**FLOW, "nodes": [PLAN, {**LOOK, "tool": None}, PAY, ANSWER]}, ["look"]),
        ({**FLOW, "nodes": [{**PLAN, "tool": "lookup"}, LOOK, PAY, ANSWER]}, ["plan"]),
    ],
)
def test_a_broken_reference_is_fatal_and_stops_the_other_checks(
    flow: dict[str, Any], refs: list[str]
) -> None:
    assert found(flow, constraints={"max_latency_ms": 1}) == [("fatal", "workflow_reference", refs)]


def test_a_step_with_an_undeclared_tool_is_a_warning() -> None:
    tools = [{"name": "lookup", "description": "d", "parameters": {}}]
    assert found(tools=tools) == [("warning", "workflow_tool", ["pay", "refund"])]


def test_a_forbidden_step_leaves_the_ways_around_it() -> None:
    limits = {"allowed_tools": ["lookup"], "max_latency_ms": 1200}
    assert found(constraints=limits) == [
        ("warning", "forbidden_step", ["pay", "refund"]),
        ("warning", "near_limit", ["max_latency_ms", "plan", "look", "answer"]),
    ]


def test_an_end_reachable_only_through_forbidden_steps_is_fatal() -> None:
    assert found(constraints={"allowed_tools": ["email"]})[-1] == (
        "fatal",
        "unreachable_end",
        ["plan", "answer"],
    )


def test_an_end_without_a_way_to_it_is_fatal() -> None:
    flow = {**FLOW, "edges": [["plan", "look"], ["look", "plan"]]}
    assert found(flow) == [("fatal", "unreachable_end", ["plan", "answer"])]


def test_a_required_tool_no_run_calls_is_fatal() -> None:
    flow = {**FLOW, "nodes": [*FLOW["nodes"], {"id": "mail", "kind": "tool", "tool": "email"}]}
    assert found(flow, tasks=[task("lookup", "email", "email")]) == [
        ("fatal", "required_tool_off_graph", ["t", "email"])
    ]


def test_a_required_tool_that_allowed_tools_leaves_out_is_reported_once() -> None:
    checks = [
        d[1] for d in found(tasks=[task("refund")], constraints={"allowed_tools": ["lookup"]})
    ]
    assert checks == ["tool_contradiction", "forbidden_step"]


@pytest.mark.parametrize(
    ("limits", "flow", "expected"),
    [
        ({"max_latency_ms": 1000}, FLOW, ("fatal", "infeasible_limit")),
        ({"max_latency_ms": 1200}, FLOW, ("warning", "near_limit")),
        ({"max_latency_ms": 1223}, FLOW, None),
        ({"max_tool_calls": 0}, FLOW, ("fatal", "infeasible_limit")),
        ({"max_tool_calls": 1}, FLOW, ("warning", "near_limit")),
        ({}, {**FLOW, "max_steps": 2}, ("fatal", "infeasible_limit")),
        ({}, {**FLOW, "max_steps": 3}, ("warning", "near_limit")),
        ({"max_cost_per_interaction_usd": 0.002}, FLOW, ("fatal", "infeasible_limit")),
        ({"max_cost_per_interaction_usd": 0.0026}, FLOW, ("warning", "near_limit")),
        ({"max_cost_per_interaction_usd": 0.003}, FLOW, None),
    ],
)
def test_each_limit_is_checked_against_the_least_a_run_needs(
    limits: dict[str, Any], flow: dict[str, Any], expected: tuple[str, str] | None
) -> None:
    result = found(flow, cost_fn=priced, constraints=limits)
    assert [(level, check) for level, check, _ in result] == ([expected] if expected else [])


def test_a_limit_names_the_steps_of_the_least_run() -> None:
    contract = AgentContract.model_validate(
        {"name": "a", "workflow": FLOW, "constraints": {"max_latency_ms": 1000}}
    )
    [diagnostic] = check_contract(contract).diagnostics
    assert diagnostic.refs == ["max_latency_ms", "plan", "look", "answer"]
    assert diagnostic.message == "a run needs at least 1100 ms, over max_latency_ms of 1000"


def test_without_prices_the_cost_cap_is_not_checked() -> None:
    assert found(constraints={"max_cost_per_interaction_usd": 0}) == [
        ("info", "cost_not_checked", ["max_cost_per_interaction_usd"])
    ]


def test_a_start_that_is_also_an_end_is_a_run_of_one_step() -> None:
    flow = {"nodes": [{"id": "a", "kind": "llm"}], "start": "a", "end": ["a"], "max_steps": 1}
    assert found(flow) == [("warning", "near_limit", ["max_steps", "a"])]


@pytest.mark.parametrize(
    "flow",
    [
        {**FLOW, "max_steps": 0},
        {**FLOW, "nodes": [{**PLAN, "min_latency_ms": -1}, LOOK, PAY, ANSWER]},
        {**FLOW, "nodes": [{**PLAN, "kind": "end"}, LOOK, PAY, ANSWER]},
    ],
)
def test_a_negative_minimum_or_an_unknown_kind_does_not_load(flow: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AgentContract.model_validate({"name": "agent", "workflow": flow})


def test_without_the_solver_the_check_is_skipped_with_a_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "z3", None)
    assert found(tasks=[task("refund")], constraints={"max_latency_ms": 1500}) == [
        ("info", "joint_check_skipped", [])
    ]
    assert found(constraints={"max_latency_ms": 1500}) == []
