"""Session ids, crossing costs, ``llm_call`` steps and the manifest of a recorded suite."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from agentanvil.backends import pricing
from agentanvil.exceptions import RecordingError
from agentanvil.pipeline import PipelineConfig, RecordingManifest, RunRecording, session_id
from agentanvil.pipeline.recording import crossing_cost, llm_step, run_key
from agentanvil.record_replay.proxy_log import Crossing

PRICES = {"toy-model": {"input": 0.001, "output": 0.002}}


def crossing(response: dict[str, Any], *, model: str = "toy-model", k: int = 0) -> Crossing:
    return Crossing(
        session_id="s-r0-agent",
        role="agent",
        k=k,
        index=k,
        source="live",
        seed=None,
        tools_order=None,
        request_hash="sha256:" + "ab" * 32,
        response_hash="sha256:" + "cd" * 32,
        request={"model": model, "messages": []},
        response=response,
        latency_ms=12,
    )


USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 3000,
    "completion_tokens_details": {"reasoning_tokens": 2000},
}


def test_session_ids_come_from_scenario_and_repeat_not_run_id() -> None:
    assert session_id("known-order", 3, "agent") == "known-order-r3-agent"
    assert session_id("known-order", 3, "judge") == "known-order-r3-judge"
    assert run_key("known_order-2", 0) == "known_order-2-r0"


@pytest.mark.parametrize("scenario_id", ["order 7", "pedido/7", "café", "x" * 51])
def test_unsafe_scenario_ids_get_a_hashed_session_id(scenario_id: str) -> None:
    sid = session_id(scenario_id, 12, "judge")
    name, repeat, role = sid.rsplit("-", 2)
    assert (len(name), name[0], repeat, role) == (17, "s", "r12", "judge")
    assert sid != session_id(scenario_id + "!", 12, "judge")
    assert len(session_id("y" * 50, 999_999, "judge")) <= 64


def test_a_scenario_id_shaped_like_a_hashed_one_keeps_its_own_name() -> None:
    hashed = run_key("order 7", 0).removesuffix("-r0")
    assert run_key(hashed, 0) != run_key("order 7", 0)
    assert run_key("s" + "a" * 15, 0) == "s" + "a" * 15 + "-r0"


def test_crossings_are_priced_with_reasoning_billed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pricing, "_TABLE", PRICES)
    cost = crossing_cost(crossing({"model": "toy-model", "usage": USAGE}))
    # 1000 input tokens at 0.001/1K, 1000 output + 2000 reasoning at 0.002/1K
    assert cost.model_dump() == {"cost_usd": Decimal("0.007"), "priced": True, "latency_ms": 12}


def test_an_unpriced_model_costs_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pricing, "_TABLE", PRICES)
    cost = crossing_cost(crossing({"model": "local-llama", "usage": USAGE}, model="local-llama"))
    assert (cost.cost_usd, cost.priced) == (Decimal(0), False)


def test_a_crossing_becomes_an_llm_call_step() -> None:
    response = {
        "model": "toy-model-2026",
        "usage": USAGE,
        "choices": [{"index": 0, "finish_reason": "length", "message": {}}],
    }
    cost = crossing_cost(crossing(response)).model_copy(update={"cost_usd": Decimal("0.5")})
    step = llm_step(crossing(response, k=2), cost, 4)
    assert (step.step_id, step.type, step.timestamp_ns, step.duration_ms) == (
        "llm-2",
        "llm_call",
        4,
        12,
    )
    assert step.llm_call is not None
    call = step.llm_call.model_dump()
    assert call == {
        "provider": "openai",
        "model": "toy-model-2026",
        "prompt_hash": "ab" * 8,
        "prompt_tokens": 1000,
        "output_tokens": 1000,
        "reasoning_tokens": 2000,
        "cost_usd": Decimal("0.5"),
        "finish_reason": "length",
    }


def test_a_response_without_usage_or_choices_still_makes_a_step() -> None:
    step = llm_step(crossing({}), crossing_cost(crossing({})), 0)
    assert step.llm_call is not None
    assert (step.llm_call.model, step.llm_call.prompt_tokens, step.llm_call.finish_reason) == (
        "toy-model",
        0,
        "unknown",
    )


def test_the_manifest_round_trips_through_its_file(tmp_path: Path) -> None:
    manifest = RecordingManifest(
        contract_hash="sha256:0",
        config=PipelineConfig(repeats=2, ks=(1, 2)),
        scenarios=[],
        judge_model=None,
        runs={"a-r0": RunRecording(duration_ms=40)},
    )
    manifest.write(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manifest.json"]
    assert RecordingManifest.read(tmp_path) == manifest


@pytest.mark.parametrize(
    "text", [None, "{}", '{"version": "2"}'], ids=["missing", "empty", "version"]
)
def test_a_missing_or_invalid_manifest_is_a_recording_error(
    tmp_path: Path, text: str | None
) -> None:
    if text is not None:
        (tmp_path / "manifest.json").write_text(text, encoding="utf-8")
    with pytest.raises(RecordingError, match="manifest"):
        RecordingManifest.read(tmp_path)
