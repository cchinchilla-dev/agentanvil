"""The toy LLM suite end to end: replayed offline against its recording and golden report."""

from __future__ import annotations

import json
from pathlib import Path

from agentanvil.pipeline import GOLDEN, ProxyBoundary, golden_text
from tests.fixtures.toy_llm import RECORDING, ROOT, Upstream, run_toy_llm
from tests.pipeline.test_llm_boundary import costs, offline, record


async def test_toy_llm_suite_replays_offline_to_the_golden_report() -> None:
    async with ProxyBoundary(RECORDING, mode="replay", client=offline()) as boundary:
        suite = await run_toy_llm(boundary)
    golden = (ROOT / GOLDEN).read_text(encoding="utf-8")
    assert golden_text(suite.model_dump(mode="json")) == golden


async def test_record_then_replay_reports_match(tmp_path: Path) -> None:
    recorded = await record(tmp_path / "rec")
    async with ProxyBoundary(tmp_path / "rec", mode="replay", client=offline()) as boundary:
        replayed = await run_toy_llm(boundary)
    report = golden_text(recorded.model_dump(mode="json"))
    assert golden_text(replayed.model_dump(mode="json")) == report
    assert costs(replayed) == costs(recorded)
    assert replayed.cost_usd == recorded.cost_usd


async def test_judge_goes_through_the_proxy_with_direct_backend(tmp_path: Path) -> None:
    upstream = Upstream()
    suite = await record(tmp_path / "rec", upstream)
    judged = [r for r in upstream.requests if r.get("tools")]
    assert len(judged) == 8
    assert {r["model"] for r in judged} == {"gpt-4.1-mini"}
    log = (tmp_path / "rec" / "sessions" / "known-order-r0-judge.jsonl").read_text(encoding="utf-8")
    crossings = [json.loads(line) for line in log.splitlines() if '"crossing"' in line]
    assert [(c["role"], c["k"]) for c in crossings] == [("judge", 0), ("judge", 1)]
    assert suite.runs[0].record.metadata.backend == "direct"
