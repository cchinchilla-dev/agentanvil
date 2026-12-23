"""`ProxyBoundary` cleans up after cancellation, failed starts, timeouts and broken judges."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import anyio
import pytest

from agentanvil.exceptions import RecordingError, ReplayDivergenceError
from agentanvil.pipeline import PipelineConfig, ProxyBoundary, proxy_sessions, run_scenarios
from agentanvil.record_replay.proxy_session import ProxySession
from agentanvil.runner import SubprocessRunner
from tests.fixtures.toy_llm import AGENT, Upstream, contract, run_toy_llm
from tests.pipeline.test_judge_routing import ONE
from tests.pipeline.test_llm_boundary import offline, record


async def test_a_cancelled_suite_still_stops_the_proxy(tmp_path: Path) -> None:
    await record(tmp_path / "rec")
    boundary = ProxyBoundary(tmp_path / "rec", mode="replay", client=offline())
    with anyio.move_on_after(0.2):
        async with boundary:
            server, scratch, thread = boundary._server, boundary._scratch, boundary._thread
            await anyio.sleep(5)
    assert server is not None and scratch is not None
    assert server.client.is_closed
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert not scratch.exists()
    assert boundary._server is None


async def test_a_run_cancelled_during_a_call_still_closes_its_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed = threading.Event()
    close = ProxySession.close

    def signalled(session: ProxySession) -> dict[str, int]:
        try:
            return close(session)
        finally:
            closed.set()

    monkeypatch.setattr(ProxySession, "close", signalled)
    upstream = Upstream(delay_s=0.8)
    log = tmp_path / "rec" / "sessions" / "known-order-r0-agent.jsonl"
    async with ProxyBoundary(tmp_path / "rec", mode="record", client=upstream.transport()) as b:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(run_toy_llm, b)
            assert await anyio.to_thread.run_sync(upstream.called.wait, 30)
            tasks.cancel_scope.cancel()
        assert b._running().sessions == {}
        assert await anyio.to_thread.run_sync(closed.wait, 30)
    assert log.read_text(encoding="utf-8").splitlines()[-1].startswith('{"crossings"')


async def test_a_record_that_cannot_bind_leaves_its_directory_reusable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError(48, "Address already in use")

    with monkeypatch.context() as patched:
        patched.setattr(proxy_sessions, "ProxyServer", refuse)
        with pytest.raises(RecordingError, match="cannot start the proxy"):
            async with ProxyBoundary(tmp_path / "rec", mode="record"):
                pass
    assert not (tmp_path / "rec").exists()
    await record(tmp_path / "rec")


async def test_two_records_never_share_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with ProxyBoundary(tmp_path / "rec", mode="record"):
        late = ProxyBoundary(tmp_path / "rec", mode="record")
        # as if it had found the directory empty just before the first one took it
        monkeypatch.setattr(late, "_prepare_logs", lambda: tmp_path / "rec" / "sessions")
        with pytest.raises(RecordingError, match="cannot start the proxy"):
            async with late:
                pass
        assert (tmp_path / "rec" / "sessions").is_dir()


async def test_a_record_that_cannot_write_is_a_recording_error(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x", encoding="utf-8")
    with pytest.raises(RecordingError, match="cannot start the proxy"):
        async with ProxyBoundary(tmp_path / "file" / "rec", mode="record"):
            pass


async def test_a_replay_that_cannot_bind_leaves_no_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await record(tmp_path / "rec")
    made: list[str] = []
    real = tempfile.mkdtemp

    def mkdtemp(prefix: str) -> str:
        made.append(real(prefix=prefix, dir=tmp_path))
        return made[-1]

    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError(49, "Can't assign requested address")

    monkeypatch.setattr(proxy_sessions.tempfile, "mkdtemp", mkdtemp)
    monkeypatch.setattr(proxy_sessions, "ProxyServer", refuse)
    with pytest.raises(RecordingError, match="cannot start the proxy"):
        async with ProxyBoundary(tmp_path / "rec", mode="replay"):
            pass
    assert len(made) == 1
    assert not Path(made[0]).exists()


async def test_a_timed_out_run_neither_blocks_the_loop_nor_replays(tmp_path: Path) -> None:
    config = PipelineConfig(timeout_ms=1500)
    gaps: list[float] = []

    async def ticker() -> None:
        last = time.monotonic()
        try:
            while True:
                await anyio.sleep(0.05)
                gaps.append(time.monotonic() - last)
                last = time.monotonic()
        finally:
            gaps.append(time.monotonic() - last)

    upstream = Upstream(delay_s=3)
    async with (
        ProxyBoundary(tmp_path / "rec", mode="record", client=upstream.transport()) as b,
        anyio.create_task_group() as tasks,
    ):
        tasks.start_soon(ticker)
        runner = SubprocessRunner(interpreter=[sys.executable, "-u"])
        suite = await run_scenarios(
            contract(), ONE, AGENT, runner=runner, config=config, boundary=b
        )
        await anyio.sleep(0.2)
        tasks.cancel_scope.cancel()
    assert suite.runs[0].record.trace.steps[-1].type == "error"
    assert max(gaps) < 0.5
    async with ProxyBoundary(tmp_path / "rec", mode="replay", client=offline()) as b:
        runner = SubprocessRunner(interpreter=[sys.executable, "-u"])
        with pytest.raises(ReplayDivergenceError, match="errored when recorded and did not"):
            await run_scenarios(contract(), ONE, AGENT, runner=runner, config=config, boundary=b)


async def test_a_broken_judge_answer_still_closes_its_session(tmp_path: Path) -> None:
    upstream = Upstream(broken_judge=True)
    async with ProxyBoundary(tmp_path / "rec", mode="record", client=upstream.transport()) as b:
        with pytest.raises(Exception) as caught:
            await run_toy_llm(b, env=dict(os.environ))
        assert b._server is not None
        assert b._server.sessions == {}
    log = (tmp_path / "rec" / "sessions" / "known-order-r0-judge.jsonl").read_text(encoding="utf-8")
    assert log.splitlines()[-1].startswith('{"crossings"')
    assert caught.value is not None
