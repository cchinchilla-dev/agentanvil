"""A runner that answers from a script instead of starting the agent."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentanvil.runner import Runner, RunnerResult

Script = Callable[[dict[str, Any]], RunnerResult]


def answered(response: object = "ok", *, elapsed_ms: int = 40, **fields: object) -> RunnerResult:
    """A clean run whose stdout holds ``response`` and any other protocol ``fields``."""
    stdout = json.dumps({"response": response, **fields})
    return RunnerResult(
        stdout=stdout, stderr="", exit_code=0, elapsed_ms=elapsed_ms, timed_out=False
    )


class FakeRunner(Runner):
    """Answers every run with ``answer``, or with ``answer(stdin)``, and keeps what each run got."""

    name = "fake"

    def __init__(self, answer: Script | RunnerResult) -> None:
        self._answer = answer
        self.calls: list[dict[str, Any]] = []

    async def run(
        self,
        *,
        agent_path: Path,
        scenario_json: str,
        timeout_ms: int,
        env: dict[str, str] | None = None,
    ) -> RunnerResult:
        stdin = json.loads(scenario_json)
        self.calls.append({"stdin": stdin, "timeout_ms": timeout_ms, "env": env})
        return self._answer if isinstance(self._answer, RunnerResult) else self._answer(stdin)
