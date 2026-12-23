"""A suite's LLM calls behind the proxy: the agent's and the judge's, recorded or replayed."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Mapping, Sequence

from pydantic import ValidationError

from agentanvil.core.models import Scenario
from agentanvil.core.traces import Step
from agentanvil.evaluator import SingleJudge
from agentanvil.exceptions import RecordingError, ReplayDivergenceError
from agentanvil.pipeline.config import PipelineConfig
from agentanvil.pipeline.judge_sessions import JudgeSessions
from agentanvil.pipeline.recording import (
    RecordingManifest,
    RunRecording,
    crossing_cost,
    llm_step,
    run_key,
    session_id,
)
from agentanvil.record_replay.proxy_log import RoleConfig


class ProxyBoundary(JudgeSessions):
    """Puts each run's agent and judge behind the proxy, with ``async with``.

    ``record`` sends the agent's calls to ``upstream`` and the judge's to
    ``judge_upstream`` or, when it is None, its `DirectBackend`'s base URL, with
    ``api_key``. It writes the session logs and ``manifest.json`` to the empty
    ``recording_dir``. ``replay`` serves every call from that recording without
    the network and reuses the costs and latencies it measured; a call the
    recording does not have, one it has and the run never makes, or a run that
    errors in one and not the other raises `ReplayDivergenceError`.
    """

    async def __aenter__(self) -> ProxyBoundary:
        if self.mode == "replay":
            self._manifest = RecordingManifest.read(self.recording_dir)
        await super().__aenter__()
        return self

    def open_suite(
        self,
        contract_hash: str,
        config: PipelineConfig,
        scenarios: Sequence[Scenario],
        judge: SingleJudge | None,
        *,
        timeout_ms: int | None = None,
    ) -> None:
        """Start a record; in replay, `RecordingError` unless the suite is the recorded one.

        A record refuses, before any run, a second suite, an upstream that is not
        an http(s) URL and a judge it cannot send upstream. With ``timeout_ms``,
        the proxy waits no longer for an answer, so a run killed during a call
        ends soon after.
        """
        suite = RecordingManifest(
            contract_hash=contract_hash,
            config=config,
            scenarios=list(scenarios),
            judge_model=judge.model if judge is not None else None,
        )
        if self.mode == "record":
            if self._manifest is not None:
                raise RecordingError("a recording holds one suite: use another ProxyBoundary")
            self._judge_target = self._judge_upstream(judge)
            for url in (self.upstream, self._judge_target):
                try:
                    RoleConfig(upstream=url or self.upstream)
                except ValidationError as exc:
                    raise RecordingError(f"upstream {url!r} is not an http(s) URL") from exc
            if timeout_ms is not None:
                self.limit_upstream(timeout_ms)
            self._manifest = suite
            return
        recorded = self._recorded()
        for field in ("contract_hash", "config", "scenarios", "judge_model"):
            if getattr(recorded, field) != getattr(suite, field):
                raise RecordingError(f"the recording was made with another {field}")

    def close_suite(self) -> None:
        """Write the manifest of a record; a replay leaves the recording as it was."""
        if self.mode == "record":
            self._recorded().write(self.recording_dir)

    @contextlib.asynccontextmanager
    async def agent(self, scenario_id: str, repeat: int) -> AsyncIterator[str]:
        """The agent session of one run, open while the agent runs; yields its id."""
        sid = session_id(scenario_id, repeat, "agent")
        self.open(sid, "agent")
        finished = False
        try:
            yield sid
            finished = True
        finally:
            missing = await self._close(sid)
        if finished:
            self.check_session(sid, missing)

    def agent_env(self, sid: str, base: Mapping[str, str]) -> dict[str, str]:
        """What the agent's environment gains: its session's base URL, and more.

        ``NO_PROXY`` and ``no_proxy`` gain 127.0.0.1, so an ``HTTP_PROXY`` does
        not catch the calls to the proxy; a replay adds a placeholder key.
        """
        url = self.url(sid, "agent")
        given = f"{base.get('NO_PROXY', '')},{base.get('no_proxy', '')},127.0.0.1"
        hosts = list(dict.fromkeys(h.strip() for h in given.split(",") if h.strip()))
        if "*" in hosts:
            hosts = ["*"]  # urllib and requests read "*" only as the whole value
        extra = {"OPENAI_BASE_URL": url, "OPENAI_API_BASE": url}
        extra["NO_PROXY"] = extra["no_proxy"] = ",".join(hosts)
        if self.mode == "replay" and not base.get("OPENAI_API_KEY"):
            extra["OPENAI_API_KEY"] = (
                "agentanvil-replay"  # most clients refuse to start without one
            )
        return extra

    def agent_result(
        self, scenario_id: str, repeat: int, measured_ms: int, *, errored: bool
    ) -> tuple[list[Step], int]:
        """The run's ``llm_call`` steps and latency: measured when recording, recorded in replay."""
        key = run_key(scenario_id, repeat)
        crossings = self.crossings(session_id(scenario_id, repeat, "agent"), "agent")
        if self.mode == "record":
            costs = [crossing_cost(crossing) for crossing in crossings]
            run = RunRecording(duration_ms=measured_ms, errored=errored, agent=costs)
            self._recorded().runs[key] = run
            duration_ms = measured_ms
        else:
            run = self._run(key)
            if run.errored != errored:
                was, now = ("errored", "did not") if run.errored else ("did not error", "errored")
                raise ReplayDivergenceError(
                    f"run {key!r} {was} when recorded and {now} in replay; a recorded timeout"
                    " or upstream error is not reproduced"
                )
            if len(run.agent) != len(crossings):
                raise RecordingError(f"run {key!r}: the manifest and the session log disagree")
            costs, duration_ms = run.agent, run.duration_ms
        steps = [
            llm_step(c, cost, i) for i, (c, cost) in enumerate(zip(crossings, costs, strict=True))
        ]
        return steps, duration_ms
