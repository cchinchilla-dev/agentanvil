"""Runner protocol in code: a scenario as the agent's stdin, its stdout as response and steps.

`build_input` writes the JSON that `docs/runner-protocol.md` specifies for
stdin. `parse_output` reads a `RunnerResult` back into an `AgentOutput`: the
final response, one step per reported tool call and the run's latency as the
agent measured it. A timeout, a non-zero exit or stdout that breaks the
protocol never raises; it becomes an error step.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal, NoReturn

from pydantic import BaseModel, Field

from agentanvil import __version__
from agentanvil.core.models import Scenario
from agentanvil.core.traces import ErrorStep, Step, ToolCallStep
from agentanvil.runner.base import RunnerResult

ErrorKind = Literal["timeout", "exit", "protocol"]

_STDERR_TAIL = 4000
_MAX_DEPTH = 64
_INT64_MAX = 2**63 - 1


class AgentOutput(BaseModel):
    """What one run of the agent produced, decoded from its stdout.

    ``response`` is ``None`` when the run failed; an object response is kept
    as JSON text with sorted keys. ``duration_ms`` is the run's latency as the
    agent reported it in ``metadata.duration_ms``, or ``None``.
    """

    response: str | None = None
    steps: list[Step] = Field(default_factory=list)
    duration_ms: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def error(self) -> ErrorStep | None:
        """The first error the run recorded: the one that ended it, or a malformed tool call."""
        return next((s.error for s in self.steps if s.error is not None), None)


def build_input(scenario: Scenario, *, run_id: str, seed: int | None, repeat: int) -> str:
    """The protocol's stdin for one run of ``scenario``, byte-stable for the same arguments."""
    payload = {
        "scenario_id": scenario.id,
        "inputs": {"input": scenario.input},
        "context": {
            "agentanvil_version": __version__,
            "run_id": run_id,
            "seed": seed,
            "repeat": repeat,
            "task_id": scenario.task_id,
        },
    }
    return json.dumps(payload, sort_keys=True)


def parse_output(result: RunnerResult) -> AgentOutput:
    """Decode one run's `RunnerResult` as the runner protocol defines it.

    A timeout, a non-zero exit or stdout that is not a protocol object gives a
    single error step (``step_id="error"``) and no response. A malformed tool
    call becomes an error step of its own, with the id its tool step would have
    had, and the rest of the output is kept. It never raises, and what it
    returns always serialises to JSON.
    """
    if result.timed_out:
        return _failed("timeout", "the agent did not finish before the timeout", result.stderr)
    if result.exit_code != 0:
        code = result.exit_code
        shown = f"code {code}" if abs(code) <= _INT64_MAX else "an out-of-range code"
        return _failed("exit", f"the agent exited with {shown}", result.stderr)
    payload = _payload(result.stdout)
    if isinstance(payload, str):
        return _failed("protocol", payload, result.stderr)
    response = payload.get("response")
    if not isinstance(response, str | dict):
        return _failed("protocol", "response is missing or not a string or object", result.stderr)
    calls = payload.get("tool_calls")
    if calls is not None and not isinstance(calls, list):
        return _failed("protocol", "tool_calls is not a list", result.stderr)
    metadata = payload.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        return _failed("protocol", "metadata is not an object", result.stderr)
    metadata = metadata or {}
    return AgentOutput(
        response=response
        if isinstance(response, str)
        else json.dumps(response, sort_keys=True, ensure_ascii=False),
        steps=[_tool_step(i, call) for i, call in enumerate(calls or [])],
        duration_ms=_duration(metadata.get("duration_ms")),
        metadata=metadata,
    )


def _payload(stdout: str) -> dict[str, Any] | str:
    """The stdout object, or why the protocol cannot accept it.

    Strict JSON only (no ``NaN``, ``Infinity`` or out-of-range numbers), at
    most `_MAX_DEPTH` levels of nesting, and valid Unicode, so every value it
    keeps can be stored and hashed as JSON.
    """
    try:
        payload = json.loads(stdout, parse_constant=_reject, parse_float=_finite)
    except (ValueError, RecursionError):
        return "stdout is not a single JSON object"
    if not isinstance(payload, dict):
        return "stdout is not a single JSON object"
    if _nested_deeper(payload, _MAX_DEPTH):
        return f"stdout nests deeper than {_MAX_DEPTH} levels"
    try:
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        return "stdout holds a lone surrogate, which is not valid Unicode"
    return payload


def _reject(name: str) -> NoReturn:
    raise ValueError(f"{name} is not JSON")


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} is out of range")
    return value


def _nested_deeper(value: object, limit: int) -> bool:
    """Whether the arrays and objects in ``value`` nest more than ``limit`` levels."""
    if not isinstance(value, dict | list):
        return False
    if limit == 0:
        return True
    children = value.values() if isinstance(value, dict) else value
    return any(_nested_deeper(child, limit - 1) for child in children)


def _tool_step(index: int, call: object) -> Step:
    """One reported tool call as a ``tool_call`` step, or an error step if it is malformed."""
    step_id = f"tool-{index}"
    reason = _malformed(call)
    if reason is not None or not isinstance(call, dict):
        error = ErrorStep(kind="protocol", message=f"tool call {index}: {reason}")
        return Step(step_id=step_id, type="error", timestamp_ns=index, error=error)
    arguments = call.get("arguments")
    return Step(
        step_id=step_id,
        type="tool_call",
        timestamp_ns=index,
        duration_ms=_duration(call.get("duration_ms")),
        tool_call=ToolCallStep(
            tool_name=call["name"],
            args_hash=_short_hash(arguments),
            success=call.get("success") is not False,
            result_hash=_short_hash(call["result"]) if "result" in call else None,
            arguments=arguments if isinstance(arguments, dict) else None,
        ),
    )


def _malformed(call: object) -> str | None:
    """Why a reported tool call breaks the protocol, or ``None`` if it does not."""
    if not isinstance(call, dict):
        return "not an object"
    if not isinstance(call.get("name"), str) or not call["name"]:
        return "name is missing or not a non-empty string"
    if not isinstance(call.get("success"), bool | None):
        return "success is not a boolean"
    return None


def _duration(value: object) -> int | None:
    """A reported duration in milliseconds, kept only when it is a non-negative 64-bit integer."""
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _INT64_MAX:
        return value
    return None


def _short_hash(value: object) -> str:
    """First 16 hex chars of the SHA-256 of ``value`` as canonical JSON, as in `core.traces`."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8", "backslashreplace")).hexdigest()[:16]


def _failed(kind: ErrorKind, message: str, stderr: str) -> AgentOutput:
    """A run that produced no usable output: one error step with the tail of stderr."""
    tail = stderr[-_STDERR_TAIL:].encode("utf-8", "backslashreplace").decode("utf-8")
    error = ErrorStep(kind=kind, message=message, traceback=tail or None)
    return AgentOutput(steps=[Step(step_id="error", type="error", timestamp_ns=0, error=error)])
