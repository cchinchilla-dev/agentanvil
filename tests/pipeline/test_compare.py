"""Normalising a report before comparing it with its golden."""

from __future__ import annotations

import copy
import json

from agentanvil.core.contracts import AgentContract, Constraints
from agentanvil.pipeline import golden_text, normalise_report
from agentanvil.record_replay.normalize import JSONObject
from tests.evaluator.runs import evaluate, llm_step, tool_step

REPORT: JSONObject = {
    "cost_usd": "0.004",
    "config": {"timeout_ms": 60000},
    "runs": [
        {
            "record": {
                "metadata": {
                    "timestamp_iso": "2026-12-15T10:00:00Z",
                    "agentanvil_version": "0.1.2",
                    "python_version": "3.12.1",
                    "platform": "darwin-arm64",
                    "runner": "subprocess",
                },
                "contract": {"constraints": {"max_latency_ms": 500}},
                "trace": {
                    "duration_ms": 812,
                    "steps": [{"step_id": "tool-0", "duration_ms": 3, "llm_call": None}],
                },
            },
            "objective": {"latency_ms": 812, "cost_usd": "0", "token_count": 0},
            "judge": {"calls": [{"verdict": None, "latency_ms": 850, "cost_usd": "0.002"}]},
        }
    ],
}


def test_volatile_fields_go_under_any_prefix() -> None:
    run = normalise_report(REPORT)["runs"][0]  # type: ignore[index]
    assert run["record"]["metadata"] == {"runner": "subprocess"}  # type: ignore[index]
    assert run["record"]["trace"] == {"steps": [{"step_id": "tool-0", "llm_call": None}]}  # type: ignore[index]
    assert run["objective"] == {"token_count": 0}  # type: ignore[index]
    assert run["judge"] == {"calls": [{"verdict": None}]}  # type: ignore[index]


def test_fields_that_only_contain_a_suffix_stay() -> None:
    out = normalise_report(REPORT)
    assert "cost_usd" not in out
    assert out["config"] == {"timeout_ms": 60000}
    assert out["runs"][0]["record"]["contract"] == {"constraints": {"max_latency_ms": 500}}  # type: ignore[index]


def test_a_metadata_suffix_needs_its_parent_key() -> None:
    assert normalise_report({"platform": "x", "env": {"platform": "y"}}) == {
        "platform": "x",
        "env": {"platform": "y"},
    }


def test_latency_and_cost_findings_lose_the_value_they_quote() -> None:
    limits = Constraints(max_latency_ms=100, max_cost_per_interaction_usd=0.01, max_tool_calls=0)
    contract = AgentContract(name="r", constraints=limits)

    def report(ms: int, cost: str) -> JSONObject:
        steps = (llm_step("llm-0", duration_ms=ms, cost=cost), tool_step("tool-0", "lookup", {}))
        return evaluate(contract, *steps).model_dump(mode="json")

    out = normalise_report(report(301, "0.02"))
    assert out == normalise_report(report(302, "0.03"))
    findings = out["constraint_compliance"]["findings"]  # type: ignore[index, call-overload]
    assert [(f["ref"], f.get("message")) for f in findings] == [  # type: ignore[index, union-attr]
        ("max_latency_ms", None),
        ("max_cost_per_interaction_usd", None),
        ("max_tool_calls", "1 tool calls over 0"),
    ]


def test_normalising_leaves_the_report_as_it_was() -> None:
    before = copy.deepcopy(REPORT)
    normalise_report(REPORT)
    assert before == REPORT


def test_golden_text_is_sorted_indented_json_with_a_final_newline() -> None:
    text = golden_text({"b": 1, "a": {"latency_ms": 3, "é": True}})
    assert text == '{\n  "a": {\n    "é": true\n  },\n  "b": 1\n}\n'
    assert json.loads(text) == {"a": {"é": True}, "b": 1}
