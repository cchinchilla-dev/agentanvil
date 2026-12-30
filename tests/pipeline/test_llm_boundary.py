"""`ProxyBoundary` with the toy LLM agent: what a record writes and what a replay reuses."""

from __future__ import annotations

import json
import os
import sys
from decimal import Decimal
from http.client import HTTPConnection
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import anyio
import httpx
import pytest

from agentanvil.backends import pricing
from agentanvil.exceptions import RecordingError
from agentanvil.pipeline import ProxyBoundary, RecordingManifest, SuiteResult
from agentanvil.runner import RunnerResult, SubprocessRunner
from tests.fixtures.toy_llm import Upstream, run_toy_llm

ECHO = Path(__file__).resolve().parent.parent / "fixtures" / "runner_agents" / "echo.py"
PLACEHOLDER = "<value>"


def offline() -> httpx.Client:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"a replay reached the upstream: {request.url}")

    return httpx.Client(transport=httpx.MockTransport(refuse))


async def record(directory: Path, upstream: Upstream | None = None) -> SuiteResult:
    upstream = upstream or Upstream()
    async with ProxyBoundary(directory, mode="record", client=upstream.transport()) as boundary:
        return await run_toy_llm(boundary)


async def replay(directory: Path, **env: str) -> SuiteResult:
    async with ProxyBoundary(directory, mode="replay", client=offline()) as boundary:
        return await run_toy_llm(boundary, env={**os.environ, **env} if env else None)


def costs(suite: SuiteResult) -> list[tuple[Decimal, list[Decimal]]]:
    return [
        (run.objective.cost_usd, [c.cost_usd for c in run.judge.calls] if run.judge else [])
        for run in suite.runs
    ]


async def test_record_writes_session_logs_and_a_manifest(tmp_path: Path) -> None:
    upstream = Upstream()
    suite = await record(tmp_path / "rec", upstream)
    logs = sorted(p.name for p in (tmp_path / "rec" / "sessions").iterdir())
    assert logs == [
        f"{sid}-r{n}-{role}.jsonl"
        for sid in ("known-order", "unknown-order")
        for n in (0, 1)
        for role in ("agent", "judge")
    ]
    manifest = RecordingManifest.read(tmp_path / "rec")
    assert sorted(manifest.runs) == [
        "known-order-r0",
        "known-order-r1",
        "unknown-order-r0",
        "unknown-order-r1",
    ]
    assert manifest.judge_model == "gpt-4.1-mini"
    assert [len(r.agent) for r in manifest.runs.values()] == [1, 1, 1, 1]
    assert [len(r.judge) for r in manifest.runs.values()] == [2, 2, 2, 2]
    assert len(upstream.requests) == 12
    assert [s.step_id for s in suite.runs[0].record.trace.steps] == ["llm-0"]
    assert suite.runs[0].objective.cost_usd > 0


async def test_record_needs_an_empty_directory(tmp_path: Path) -> None:
    (tmp_path / "old.txt").write_text("x", encoding="utf-8")
    with pytest.raises(RecordingError, match="is not empty"):
        async with ProxyBoundary(tmp_path, mode="record"):
            pass


async def test_a_recording_holds_one_suite(tmp_path: Path) -> None:
    upstream = Upstream()
    async with ProxyBoundary(tmp_path / "rec", mode="record", client=upstream.transport()) as b:
        await run_toy_llm(b)
        manifest, calls = RecordingManifest.read(tmp_path / "rec"), len(upstream.requests)
        with pytest.raises(RecordingError, match="holds one suite"):
            await run_toy_llm(b)
    assert len(upstream.requests) == calls
    assert RecordingManifest.read(tmp_path / "rec") == manifest


@pytest.mark.parametrize("mode", ["record", "replay"])
async def test_the_agent_cannot_open_or_close_sessions(
    tmp_path: Path, mode: Literal["record", "replay"]
) -> None:
    if mode == "replay":
        await record(tmp_path / "rec")
    config = {"session_id": "live", "roles": {"agent": {"upstream": "http://up/v1"}}}
    async with ProxyBoundary(tmp_path / "rec", mode=mode, client=offline()) as b:
        b.open("known-order-r0-agent", "agent")
        address = urlsplit(b.url("known-order-r0-agent", "agent")).netloc

        def status(method: str, path: str, body: str | None = None) -> int:
            connection = HTTPConnection(address, timeout=10)
            try:
                connection.request(method, path, body)
                return connection.getresponse().status
            finally:
                connection.close()

        opened = await anyio.to_thread.run_sync(
            status, "POST", "/_anvil/sessions", json.dumps(config)
        )
        closed = await anyio.to_thread.run_sync(
            status, "DELETE", "/_anvil/sessions/known-order-r0-agent"
        )
        assert (opened, closed) == (404, 404)
        assert list(b._running().sessions) == ["known-order-r0-agent"]


async def test_directories_may_be_strings(tmp_path: Path) -> None:
    rec, logs = str(tmp_path / "rec"), str(tmp_path / "logs")
    async with ProxyBoundary(rec, mode="record", client=Upstream().transport()) as b:
        await run_toy_llm(b)
    async with ProxyBoundary(rec, mode="replay", log_dir=logs, client=offline()) as b:
        await run_toy_llm(b)
    assert len(list(Path(logs).iterdir())) == 8


async def test_replay_never_writes_into_the_recording(tmp_path: Path) -> None:
    await record(tmp_path / "rec")
    inside = tmp_path / "rec" / "sessions"
    with pytest.raises(RecordingError, match="outside the recording"):
        async with ProxyBoundary(tmp_path / "rec", mode="replay", log_dir=inside):
            pass
    logs = tmp_path / "logs"
    async with ProxyBoundary(tmp_path / "rec", mode="replay", log_dir=logs, client=offline()) as b:
        await run_toy_llm(b)
    assert len(list(logs.iterdir())) == 8


async def test_replay_never_calls_the_upstream_and_gives_the_same_suite(tmp_path: Path) -> None:
    recorded = await record(tmp_path / "rec")
    replayed = await replay(tmp_path / "rec")
    assert [r.passed for r in replayed.runs] == [True, False, True, False]
    assert [r.passed for r in recorded.runs] == [True, False, True, False]
    durations = [r.record.trace.duration_ms for r in recorded.runs]
    assert [r.record.trace.duration_ms for r in replayed.runs] == durations


async def test_replay_reuses_recorded_costs_after_a_price_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = await record(tmp_path / "rec")
    monkeypatch.setattr(pricing, "_TABLE", {"gpt-4o-mini": {"input": 9.0, "output": 9.0}})
    replayed = await replay(tmp_path / "rec")
    assert costs(replayed) == costs(recorded)
    assert replayed.cost_usd == recorded.cost_usd > 0


async def test_replay_reuses_recorded_judge_costs_and_latency(tmp_path: Path) -> None:
    await record(tmp_path / "rec")
    manifest = RecordingManifest.read(tmp_path / "rec")
    run = manifest.runs["known-order-r0"]
    run.judge = [c.model_copy(update={"latency_ms": 4321, "priced": False}) for c in run.judge]
    manifest.write(tmp_path / "rec")
    judged = (await replay(tmp_path / "rec")).runs[0].judge
    assert judged is not None
    assert [(c.latency_ms, c.priced) for c in judged.calls] == [(4321, False), (4321, False)]


async def test_agent_env_keeps_the_base_environment(tmp_path: Path) -> None:
    boundary = ProxyBoundary(tmp_path / "rec", mode="record")
    async with boundary, boundary.agent("echo", 0) as sid:
        base = {"PATH": os.environ["PATH"], "AGENTANVIL_PROBE": "kept", "no_proxy": "a, b"}
        env = {**base, **boundary.agent_env(sid, base)}
        result = await SubprocessRunner(interpreter=[sys.executable]).run(
            agent_path=ECHO, scenario_json="{}", timeout_ms=30_000, env=env
        )
    assert json.loads(result.stdout)["env_probe"] == "kept"
    assert env["PATH"] == os.environ["PATH"]
    assert env["OPENAI_BASE_URL"] == env["OPENAI_API_BASE"]
    assert env["OPENAI_BASE_URL"].endswith("/s/echo-r0-agent/agent/v1")
    assert "OPENAI_API_KEY" not in env
    assert env["NO_PROXY"] == env["no_proxy"] == "a,b,127.0.0.1"


class Contained(SubprocessRunner):
    """A subprocess that, as a container does, inherits nothing: it keeps what each run got."""

    inherits_env = False

    def __init__(self) -> None:
        super().__init__(interpreter=[sys.executable, "-u"])
        self.given: list[dict[str, str]] = []

    async def run(
        self,
        *,
        agent_path: Path,
        scenario_json: str,
        timeout_ms: int,
        env: dict[str, str] | None = None,
    ) -> RunnerResult:
        self.given.append(dict(env or {}))
        return await super().run(
            agent_path=agent_path,
            scenario_json=scenario_json,
            timeout_ms=timeout_ms,
            env={**os.environ, **(env or {})},
        )


async def test_a_runner_that_inherits_nothing_gets_only_the_proxys_variables(
    tmp_path: Path,
) -> None:
    runner = Contained()
    async with ProxyBoundary(tmp_path / "rec", mode="record", client=Upstream().transport()) as b:
        await run_toy_llm(b, runner=runner)
    assert runner.given
    assert all("PATH" not in env and "OPENAI_BASE_URL" in env for env in runner.given)


async def test_replay_gives_the_agent_a_placeholder_key_only_without_one(tmp_path: Path) -> None:
    await record(tmp_path / "rec")
    async with ProxyBoundary(tmp_path / "rec", mode="replay") as boundary:
        assert boundary.agent_env("x", {})["OPENAI_API_KEY"] == "agentanvil-replay"
        assert "OPENAI_API_KEY" not in boundary.agent_env("x", {"OPENAI_API_KEY": PLACEHOLDER})
