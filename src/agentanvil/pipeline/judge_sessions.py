"""The judge's session of each run, and the manifest that a `ProxyBoundary` keeps."""

from __future__ import annotations

import anyio

from agentanvil.backends.direct import DirectBackend
from agentanvil.core.contracts import AgentContract
from agentanvil.core.run_record import RunRecord
from agentanvil.evaluator import SingleJudge
from agentanvil.evaluator.judge_types import JudgeResult
from agentanvil.exceptions import BackendError, RecordingError, ReplayDivergenceError
from agentanvil.pipeline.proxy_sessions import ProxySessions
from agentanvil.pipeline.recording import (
    CrossingCost,
    RecordingManifest,
    RunRecording,
    run_key,
    session_id,
)


class JudgeSessions(ProxySessions):
    """Runs a judge through its own proxy session; the base of `ProxyBoundary`."""

    _manifest: RecordingManifest | None = None
    _judge_target: str | None = None

    async def judge(
        self,
        scenario_id: str,
        repeat: int,
        judge: SingleJudge,
        record: RunRecord,
        contract: AgentContract,
    ) -> JudgeResult:
        """``judge`` on one run, through the run's judge session, as OpenAI requests.

        Its key is this boundary's ``api_key``, not the one in ``judge.backend``.
        """
        sid = session_id(scenario_id, repeat, "judge")
        backend = DirectBackend(
            "openai", self._judge_auth, base_url=self.url(sid, "judge"), env_proxies=False
        )
        proxied = SingleJudge(backend, judge.model, temperature=judge.temperature, seed=judge.seed)
        self.open(sid, "judge", self._judge_target)
        error: BackendError | None = None
        try:
            result = await proxied.evaluate(record, contract)
        except BackendError as exc:
            error = exc
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await backend.aclose()
                finally:
                    missing = await self._close(sid)
        if error is not None:
            try:
                self.check_session(sid, missing)
            except ReplayDivergenceError as diverged:
                raise diverged from error
            raise error
        self.check_session(sid, missing)
        return self.restore_judge(scenario_id, repeat, result)

    def no_judge(self, scenario_id: str, repeat: int) -> None:
        """In replay, a run the recording judged must be judged again."""
        key = run_key(scenario_id, repeat)
        if self.mode == "replay" and self._run(key).judge:
            raise ReplayDivergenceError(f"run {key!r} was judged when recorded and is not now")

    def _judge_upstream(self, judge: SingleJudge | None) -> str | None:
        """Where a record sends the judge's calls: ``judge_upstream``, else its backend's URL."""
        if judge is None or self.judge_upstream is not None:
            return self.judge_upstream
        backend = judge.backend
        if isinstance(backend, DirectBackend) and backend.provider == "openai":
            return backend.base_url
        raise RecordingError(
            "recording a judge needs DirectBackend('openai') or judge_upstream,"
            " the OpenAI-compatible base URL of the judge's provider"
        )

    def restore_judge(self, scenario_id: str, repeat: int, result: JudgeResult) -> JudgeResult:
        """Keep each judge call's cost and latency when recording; put them back in replay."""
        key = run_key(scenario_id, repeat)
        crossings = self.crossings(session_id(scenario_id, repeat, "judge"), "judge")
        if len(crossings) != len(result.calls):
            raise RecordingError(
                f"run {key!r}: {len(result.calls)} judge calls, {len(crossings)} crossings"
            )
        run = self._run(key)
        if self.mode == "record":
            run.judge = [
                CrossingCost(cost_usd=c.cost_usd, priced=c.priced, latency_ms=c.latency_ms)
                for c in result.calls
            ]
            return result
        if len(run.judge) != len(result.calls):
            raise RecordingError(f"run {key!r}: the manifest and the judge log disagree")
        calls = [
            c.model_copy(update=cost.model_dump())
            for c, cost in zip(result.calls, run.judge, strict=True)
        ]
        return result.model_copy(update={"calls": calls})

    def _recorded(self) -> RecordingManifest:
        if self._manifest is None:
            raise RecordingError("no suite is open on this ProxyBoundary")
        return self._manifest

    def _run(self, key: str) -> RunRecording:
        run = self._recorded().runs.get(key)
        if run is None:
            raise ReplayDivergenceError(f"run {key!r} is not in the recording")
        return run
