"""Normalising a report before comparing it with its golden."""

from __future__ import annotations

import copy
import json

from agentanvil.pipeline import golden_text, normalise_report
from agentanvil.record_replay.normalize import JSONObject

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


def test_normalising_leaves_the_report_as_it_was() -> None:
    before = copy.deepcopy(REPORT)
    normalise_report(REPORT)
    assert before == REPORT


def test_golden_text_is_sorted_indented_json_with_a_final_newline() -> None:
    text = golden_text({"b": 1, "a": {"latency_ms": 3, "é": True}})
    assert text == '{\n  "a": {\n    "é": true\n  },\n  "b": 1\n}\n'
    assert json.loads(text) == {"a": {"é": True}, "b": 1}
