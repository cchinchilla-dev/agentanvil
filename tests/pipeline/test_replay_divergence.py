"""A replay that does not match its recording stops the suite."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

import pytest

from agentanvil.backends.direct import DirectBackend
from agentanvil.core.contracts import AgentContract
from agentanvil.core.models import Scenario
from agentanvil.evaluator import SingleJudge
from agentanvil.exceptions import RecordingError, ReplayDivergenceError
from agentanvil.pipeline import (
    PipelineConfig,
    ProxyBoundary,
    RecordingManifest,
    load_scenarios,
    run_scenarios,
)
from agentanvil.runner import SubprocessRunner
from tests.fixtures.toy_llm import AGENT, CONFIG, JUDGE_MODEL, ROOT, Upstream, contract
from tests.pipeline.fakes import FakeRunner, answered
from tests.pipeline.test_llm_boundary import offline, record, replay

SCENARIOS = load_scenarios(ROOT / "scenarios.yaml")


@pytest.fixture
async def recording(tmp_path: Path) -> Path:
    await record(tmp_path / "rec")
    return tmp_path / "rec"


def subprocess_runner() -> SubprocessRunner:
    return SubprocessRunner(interpreter=[sys.executable, "-u"])


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"TOY_MODEL": "gpt-4o"}, r"agent call 0 diverged from the recording \(request\)"),
        ({"TOY_CALLS": "2"}, r"agent call 1 diverged from the recording \(extra\)"),
        ({"TOY_MODEL": "gpt-4o", "TOY_SWALLOW": "1"}, r"agent call 0 diverged"),
        ({"TOY_SUFFIX": " Thanks!"}, r"judge call 0 diverged from the recording \(request\)"),
    ],
    ids=["agent-request", "agent-extra", "agent-swallows-409", "judge-request"],
)
async def test_a_divergence_raises(recording: Path, env: dict[str, str], message: str) -> None:
    with pytest.raises(ReplayDivergenceError, match=message):
        await replay(recording, **env)


async def test_replay_with_missing_crossings_raises(recording: Path) -> None:
    with pytest.raises(ReplayDivergenceError, match=r"never made recorded calls: \{'agent': 1\}"):
        await replay(recording, TOY_CALLS="0")


@pytest.mark.parametrize(
    ("contract_", "scenarios", "config", "judge_model", "field"),
    [
        (
            contract().model_copy(update={"version": "2.0"}),
            SCENARIOS,
            CONFIG,
            JUDGE_MODEL,
            "contract_hash",
        ),
        (contract(), SCENARIOS, CONFIG.model_copy(update={"seed": 7}), JUDGE_MODEL, "config"),
        (contract(), SCENARIOS[:1], CONFIG, JUDGE_MODEL, "scenarios"),
        (contract(), SCENARIOS, CONFIG, "gpt-4o", "judge_model"),
    ],
    ids=["contract", "config", "scenarios", "judge-model"],
)
async def test_replay_refuses_another_suite(
    recording: Path,
    contract_: AgentContract,
    scenarios: list[Scenario],
    config: PipelineConfig,
    judge_model: str,
    field: str,
) -> None:
    runner = FakeRunner(answered())
    judge = SingleJudge(DirectBackend("openai", ""), judge_model)
    async with ProxyBoundary(recording, mode="replay", client=offline()) as boundary:
        with pytest.raises(RecordingError, match=f"made with another {field}"):
            await run_scenarios(
                contract_,
                scenarios,
                AGENT,
                runner=runner,
                judge=judge,
                config=config,
                boundary=boundary,
            )
    assert runner.calls == []


async def test_a_run_judged_when_recorded_must_be_judged_in_replay(recording: Path) -> None:
    manifest = RecordingManifest.read(recording)
    async with ProxyBoundary(recording, mode="replay", client=offline()) as boundary:
        judge = SingleJudge(DirectBackend("openai", ""), JUDGE_MODEL)
        boundary.open_suite(manifest.contract_hash, manifest.config, manifest.scenarios, judge)
        with pytest.raises(
            ReplayDivergenceError, match="'known-order-r0' was judged when recorded"
        ):
            boundary.no_judge("known-order", 0)
        with pytest.raises(ReplayDivergenceError, match="'other-r0' is not in the recording"):
            boundary.no_judge("other", 0)


async def test_a_suite_without_a_judge_records_and_replays(tmp_path: Path) -> None:
    async def suite(mode: Literal["record", "replay"]) -> list[bool]:
        client = Upstream().transport() if mode == "record" else offline()
        async with ProxyBoundary(tmp_path / "rec", mode=mode, client=client) as boundary:
            result = await run_scenarios(
                contract(),
                SCENARIOS,
                AGENT,
                runner=subprocess_runner(),
                config=CONFIG,
                boundary=boundary,
            )
        return [run.passed for run in result.runs]

    assert await suite("record") == await suite("replay") == [True, False, True, False]


async def test_a_session_missing_from_the_recording_is_a_divergence(recording: Path) -> None:
    (recording / "sessions" / "unknown-order-r1-agent.jsonl").unlink()
    with pytest.raises(
        ReplayDivergenceError, match="'unknown-order-r1-agent' is not in the recording"
    ):
        await replay(recording)


async def test_an_upstream_error_in_the_recording_is_named(tmp_path: Path) -> None:
    await record(tmp_path / "rec", Upstream(fail_status=429))
    with pytest.raises(
        ReplayDivergenceError,
        match=r"upstream errors \(status 429 at agent call 0\), which a replay cannot",
    ):
        await replay(tmp_path / "rec")
