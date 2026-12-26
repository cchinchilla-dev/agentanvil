"""The joint check: whether one run meets a contract's limits and required tools together."""

from __future__ import annotations

from typing import Any

import pytest

from agentanvil.core import AgentContract, _joint_check, check_contract
from tests.core.test_workflow_checks import FLOW, found, priced, task

z3 = pytest.importorskip("z3")

LOOK_AND_PAY = task("refund", "lookup")


def test_a_required_tool_that_only_a_slow_path_calls_clashes_with_the_latency_limit() -> None:
    assert found(tasks=[task("refund")], constraints={"max_latency_ms": 1500}) == [
        ("fatal", "joint_infeasible", ["max_latency_ms", "t", "refund"])
    ]


def test_the_message_names_each_clause_that_clashes() -> None:
    fields = {"tasks": [task("refund")], "constraints": {"max_latency_ms": 1500}}
    contract = AgentContract.model_validate({"name": "a", "workflow": FLOW, **fields})
    (diagnostic,) = check_contract(contract).diagnostics
    assert diagnostic.message == (
        "no run of the workflow meets max_latency_ms and the required tool 'refund' "
        "of task 't' together"
    )


def test_limits_that_one_path_meets_together_report_nothing() -> None:
    limits = {"max_latency_ms": 2000, "max_tool_calls": 2}
    assert found(tasks=[task("refund")], constraints=limits) == []


def test_limits_each_met_by_a_different_path_clash_together() -> None:
    flow = {
        "nodes": [
            {"id": "plan", "kind": "llm"},
            {"id": "think", "kind": "llm", "min_latency_ms": 1000},
            {"id": "look", "kind": "tool", "tool": "lookup", "min_latency_ms": 100},
            {"id": "answer", "kind": "llm"},
        ],
        "edges": [["plan", "think"], ["think", "answer"], ["plan", "look"], ["look", "answer"]],
        "start": "plan",
        "end": ["answer"],
    }
    assert found(flow, constraints={"max_latency_ms": 500, "max_tool_calls": 0}) == [
        ("fatal", "joint_infeasible", ["max_latency_ms", "max_tool_calls"])
    ]


def test_a_cycle_needed_for_two_required_tools_counts_against_max_steps() -> None:
    flow = {**FLOW, "max_steps": 4}
    assert found(flow, tasks=[LOOK_AND_PAY], constraints={"max_tool_calls": 3}) == [
        ("fatal", "joint_infeasible", ["max_steps", "t", "refund", "lookup"])
    ]


def test_a_low_max_steps_is_named_with_the_tool_only_a_longer_run_calls() -> None:
    flow = {
        "nodes": [
            {"id": "s", "kind": "llm"},
            {"id": "a", "kind": "llm"},
            {"id": "b", "kind": "tool", "tool": "refund"},
            {"id": "c", "kind": "llm"},
            {"id": "e", "kind": "llm"},
        ],
        "edges": [["s", "e"], ["s", "a"], ["a", "b"], ["b", "c"], ["c", "e"]],
        "start": "s",
        "end": ["e"],
        "max_steps": 2,
    }
    assert ("fatal", "joint_infeasible", ["max_steps", "t", "refund"]) in found(
        flow, tasks=[task("refund")]
    )


def test_without_max_steps_the_run_is_unrolled_far_enough_for_every_required_tool() -> None:
    assert found(tasks=[LOOK_AND_PAY], constraints={"max_latency_ms": 2500}) == []
    assert found(tasks=[LOOK_AND_PAY], constraints={"max_latency_ms": 2000}) == [
        ("fatal", "joint_infeasible", ["max_latency_ms", "t", "refund", "lookup"])
    ]


def test_the_cost_limit_joins_the_check_only_with_prices() -> None:
    limits = {"max_cost_per_interaction_usd": 0.003}
    tasks = [task("refund", "lookup")]
    assert found(tasks=tasks, constraints=limits, cost_fn=priced) == [
        ("fatal", "joint_infeasible", ["max_cost_per_interaction_usd", "t", "refund", "lookup"])
    ]
    assert ("info", "cost_not_checked", ["max_cost_per_interaction_usd"]) in found(
        tasks=tasks, constraints=limits
    )


def test_two_tasks_with_the_same_clash_report_it_once() -> None:
    tasks = [task("refund"), {**task("refund"), "id": "u"}]
    assert found(tasks=tasks, constraints={"max_latency_ms": 1500}) == [
        ("fatal", "joint_infeasible", ["max_latency_ms", "t", "refund"])
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {"constraints": {"max_latency_ms": 1500}},
        {"tasks": [task("refund")]},
        {"tasks": [task("refund")], "constraints": {"max_latency_ms": 1}},
        {"tasks": [LOOK_AND_PAY], "constraints": {"max_tool_calls": 1}},
    ],
    ids=["one limit", "one required tool", "a limit already over", "a contract check fatal"],
)
def test_a_single_clause_or_an_earlier_fatal_skips_the_joint_check(fields: dict[str, Any]) -> None:
    assert all(check != "joint_infeasible" for _, check, _ in found(**fields))


def test_a_required_tool_off_allowed_tools_is_left_to_the_tool_checks() -> None:
    limits = {"max_latency_ms": 5000, "allowed_tools": ["lookup"]}
    checks = [check for _, check, _ in found(tasks=[task("refund")], constraints=limits)]
    assert "joint_infeasible" not in checks


def test_an_undecided_solver_is_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(z3.Solver, "check", lambda self, *a: z3.unknown)
    assert found(tasks=[task("refund")], constraints={"max_latency_ms": 1500}) == [
        ("warning", "joint_check_undecided", [])
    ]


def test_the_checks_share_one_time_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_joint_check, "BUDGET_S", 0.0)
    tasks = [task("refund"), {**task("lookup"), "id": "u"}]
    limits = {"max_latency_ms": 5000, "max_tool_calls": 3}
    assert found(tasks=tasks, constraints=limits) == [("warning", "joint_check_undecided", [])] * 3
