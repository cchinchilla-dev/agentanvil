"""The transport proxy running in this process, with one session per run and role."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import anyio
import httpx

from agentanvil.exceptions import RecordingError, ReplayDivergenceError
from agentanvil.pipeline.recording import SESSIONS, check_log
from agentanvil.record_replay.proxy import ProxyServer
from agentanvil.record_replay.proxy_log import Crossing, RoleConfig, SessionConfig, load_reference
from agentanvil.record_replay.proxy_session import ProxySession

_ALL = 2**31 - 1  # replay_until past any crossing: every call is served from the recording


class ProxySessions:
    """A `ProxyServer` on 127.0.0.1 in a daemon thread, started and stopped with ``async with``.

    ``record`` sends each session's calls upstream and logs them under
    ``recording_dir/sessions``. ``replay`` serves them from those logs, aborts a
    session on its first divergence, and logs to ``log_dir`` (a temporary
    directory when it is None), never to the recording. ``api_key`` is the
    judge's, sent upstream only when recording.
    """

    def __init__(
        self,
        recording_dir: str | Path,
        *,
        mode: Literal["record", "replay"],
        upstream: str = "https://api.openai.com/v1",
        judge_upstream: str | None = None,
        api_key: str = "",
        log_dir: str | Path | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.recording_dir = Path(recording_dir)
        self.mode = mode
        self.upstream = upstream
        self.judge_upstream = judge_upstream
        self._judge_auth = api_key
        self._log_dir = None if log_dir is None else Path(log_dir)
        self._client = client
        self._server: ProxyServer | None = None
        self._logs: Path | None = None
        self._scratch: Path | None = None
        self._created: list[Path] = []

    async def __aenter__(self) -> ProxySessions:
        try:
            logs = self._prepare_logs()
            # no control routes: the agent could open a live session, or close its own
            self._server = ProxyServer(("127.0.0.1", 0), logs, client=self._client, control=False)
            created = [d for d in (self.recording_dir, logs) if not d.exists()]
            logs.mkdir(parents=True, exist_ok=self.mode == "replay")  # one record per directory
            self._created = created
        except OSError as exc:
            if self._server is not None:
                self._server.server_close()
                self._server = None
            self._drop_scratch()
            raise RecordingError(f"cannot start the proxy: {exc}") from exc
        self._logs = logs
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        server, self._server = self._server, None
        with anyio.CancelScope(shield=True):
            try:
                if server is not None:
                    try:
                        await anyio.to_thread.run_sync(server.shutdown)
                    finally:
                        server.server_close()
            finally:
                self._drop_scratch()

    def _drop_scratch(self) -> None:
        """Remove a replay's temporary logs, and the directories of a record that wrote none."""
        scratch, self._scratch = self._scratch, None
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
        created, self._created = self._created, []
        for directory in reversed(created):
            try:
                os.rmdir(directory)
            except OSError:
                break  # not empty: the record wrote something

    def _prepare_logs(self) -> Path:
        sessions = self.recording_dir / SESSIONS
        if self.mode == "record":
            if self.recording_dir.exists() and any(self.recording_dir.iterdir()):
                raise RecordingError(f"recording directory {self.recording_dir} is not empty")
            return sessions
        if self._log_dir is None:
            self._scratch = Path(tempfile.mkdtemp(prefix="agentanvil-replay-"))
            return self._scratch
        if self._log_dir.resolve() == sessions.resolve():
            raise RecordingError("a replay writes its logs outside the recording it replays")
        return self._log_dir

    def url(self, sid: str, role: str) -> str:
        """The OpenAI base URL of ``role`` in session ``sid``."""
        return f"http://127.0.0.1:{self._running().server_address[1]}/s/{sid}/{role}/v1"

    def open(self, sid: str, role: str, upstream: str | None = None) -> None:
        """Open session ``sid`` with one role, sent to ``upstream`` or, in replay, its log."""
        roles = {role: RoleConfig(upstream=upstream or self.upstream)}
        if self.mode == "record":
            config = SessionConfig(session_id=sid, roles=roles)
        else:
            reference = self.recording_dir / SESSIONS / f"{sid}.jsonl"
            if not reference.exists():
                raise ReplayDivergenceError(f"session {sid!r} is not in the recording")
            config = SessionConfig(
                session_id=sid,
                roles=roles,
                reference=reference,
                replay_until=_ALL,
                on_divergence="abort",
            )
        server = self._running()
        session = ProxySession(config, self._log_path(), in_flight=server.in_flight)
        with server.sessions_lock:
            server.sessions[sid] = session

    def close(self, sid: str) -> dict[str, int]:
        """Close session ``sid``; returns the recorded calls per role that it never made."""
        return self._pop(sid).close()

    async def _close(self, sid: str) -> dict[str, int]:
        """Close ``sid`` in a thread of its own, once its call in flight has its answer.

        The close always runs: when cancelled, this returns and the thread finishes it.
        """
        session, outcome = self._pop(sid), list[dict[str, int] | Exception]()

        def run() -> None:
            try:
                outcome.append(session.close())
            except Exception as exc:  # re-raised below, in the caller's task
                outcome.append(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        await anyio.to_thread.run_sync(thread.join, abandon_on_cancel=True)
        if isinstance(outcome[0], Exception):
            raise outcome[0]
        return outcome[0]

    def _pop(self, sid: str) -> ProxySession:
        server = self._running()
        with server.sessions_lock:
            return server.sessions.pop(sid)

    def limit_upstream(self, timeout_ms: int) -> None:
        """Give up on an upstream silent for ``timeout_ms``, when the proxy owns its client."""
        if self._client is None:
            self._running().client.timeout = httpx.Timeout(timeout_ms / 1000)

    def check_session(self, sid: str, missing: Mapping[str, int]) -> None:
        """`ReplayDivergenceError` when closed session ``sid`` diverged or left calls unmade."""
        recorded = self.recording_dir / SESSIONS / f"{sid}.jsonl"
        log = self._log_path() / f"{sid}.jsonl"
        check_log(sid, log, missing, recorded if self.mode == "replay" else None)

    def crossings(self, sid: str, role: str) -> list[Crossing]:
        """The completed calls of ``role`` in closed session ``sid``, in order."""
        return load_reference(self._log_path() / f"{sid}.jsonl").get(role, [])

    def _running(self) -> ProxyServer:
        if self._server is None:
            raise RecordingError("the proxy is not running: use it as `async with`")
        return self._server

    def _log_path(self) -> Path:
        if self._logs is None:
            raise RecordingError("the proxy is not running: use it as `async with`")
        return self._logs
