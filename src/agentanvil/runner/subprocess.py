"""SubprocessRunner — local subprocess execution with timeout enforcement."""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import TYPE_CHECKING

import anyio

from agentanvil.runner.base import Runner, RunnerResult

if TYPE_CHECKING:
    from anyio.abc import ByteReceiveStream


class SubprocessRunner(Runner):
    """Spawn the agent under test as a local subprocess.

    Wire protocol: scenario JSON on stdin, response JSON on stdout, diagnostics
    on stderr. Exit code 0 = success. Timeout marks the result `timed_out=True`
    with `exit_code=-1`. An agent may exit without reading its whole input: its
    output and exit code count as usual.
    """

    name = "subprocess"

    def __init__(self, interpreter: list[str] | None = None) -> None:
        # Common patterns: ["python", "-u"] (default), ["python", "-u", "-m", "my_pkg"], etc.
        self.interpreter = interpreter or ["python", "-u"]

    async def run(
        self,
        *,
        agent_path: Path,
        scenario_json: str,
        timeout_ms: int,
        env: dict[str, str] | None = None,
    ) -> RunnerResult:
        cmd = [*self.interpreter, str(agent_path)]
        start = time.monotonic_ns()
        try:
            with anyio.fail_after(timeout_ms / 1000):
                exit_code, stdout, stderr = await _run(cmd, scenario_json.encode(), env)
        except TimeoutError:
            elapsed_ms = (time.monotonic_ns() - start) // 1_000_000
            return RunnerResult(
                stdout="",
                stderr="timeout",
                exit_code=-1,
                elapsed_ms=elapsed_ms,
                timed_out=True,
            )
        elapsed_ms = (time.monotonic_ns() - start) // 1_000_000
        return RunnerResult(
            stdout=stdout.decode("utf-8", errors="replace"),
            stderr=stderr.decode("utf-8", errors="replace"),
            exit_code=exit_code,
            elapsed_ms=elapsed_ms,
            timed_out=False,
        )


async def _run(
    cmd: list[str], stdin: bytes, env: dict[str, str] | None
) -> tuple[int, bytes, bytes]:
    """`anyio.run_process`, except that a process which stops reading ``stdin`` is no error."""
    read = [b"", b""]

    async def drain(index: int, stream: ByteReceiveStream) -> None:
        read[index] = b"".join([chunk async for chunk in stream])

    async with await anyio.open_process(cmd, env=env) as process, anyio.create_task_group() as tg:
        for index, stream in enumerate((process.stdout, process.stderr)):
            if stream is not None:
                tg.start_soon(drain, index, stream)
        if process.stdin is not None:
            with contextlib.suppress(OSError, anyio.BrokenResourceError):
                await process.stdin.send(stdin)
            await process.stdin.aclose()
        exit_code = await process.wait()
    return exit_code, read[0], read[1]
