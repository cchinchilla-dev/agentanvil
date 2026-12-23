"""What a recorded suite keeps beside its proxy logs: session ids, costs and the manifest."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from agentanvil.backends import openai_usage
from agentanvil.backends.pricing import cost_for, has_price
from agentanvil.core.models import Scenario
from agentanvil.core.traces import LLMCallStep, Step
from agentanvil.exceptions import RecordingError, ReplayDivergenceError
from agentanvil.pipeline.config import PipelineConfig
from agentanvil.record_replay.normalize import JSONObject
from agentanvil.record_replay.proxy_log import Crossing

MANIFEST = "manifest.json"
SESSIONS = "sessions"
_SAFE_ID = re.compile(r"(?!s[0-9a-f]{16}$)[A-Za-z0-9_-]{1,50}")  # not the shape of a hashed id


class CrossingCost(BaseModel):
    """Cost and latency of one recorded call, reused when the call is replayed."""

    cost_usd: Decimal
    priced: bool  # False: the model has no price, so `cost_usd` is 0 rather than its cost
    latency_ms: int


class RunRecording(BaseModel):
    """One recorded run: its latency, whether it errored, and each call's cost, in order."""

    duration_ms: int
    errored: bool = False
    agent: list[CrossingCost] = Field(default_factory=list)
    judge: list[CrossingCost] = Field(default_factory=list)


class RecordingManifest(BaseModel):
    """What a replay must match, and the measurements it reuses, keyed by run."""

    version: Literal["1"] = "1"
    contract_hash: str
    config: PipelineConfig
    scenarios: list[Scenario]
    judge_model: str | None
    runs: dict[str, RunRecording] = Field(default_factory=dict)  # key: `run_key`

    def write(self, directory: Path) -> None:
        """Write ``manifest.json`` in ``directory`` atomically, through a rename."""
        path = directory / MANIFEST
        partial = path.with_name(f".{MANIFEST}.partial")
        partial.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(partial, path)

    @classmethod
    def read(cls, directory: Path) -> RecordingManifest:
        """The manifest in ``directory``; `RecordingError` when it is missing or invalid."""
        path = directory / MANIFEST
        try:
            return cls.model_validate_json(path.read_bytes())
        except OSError as exc:
            raise RecordingError(f"cannot read the recording manifest {path}: {exc}") from exc
        except ValidationError as exc:
            raise RecordingError(f"invalid recording manifest {path}: {exc}") from exc


def run_key(scenario_id: str, repeat: int) -> str:
    """The name of one run in session ids and the manifest: ``<scenario id>-r<repeat>``.

    A scenario id outside ``[A-Za-z0-9_-]``, longer than 50 characters or that
    already looks like a replacement is replaced by ``s`` and 16 hex characters of
    its SHA-256, so the session id stays a valid proxy name.
    """
    name = scenario_id
    if _SAFE_ID.fullmatch(scenario_id) is None:
        name = "s" + hashlib.sha256(scenario_id.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    return f"{name}-r{repeat}"


def session_id(scenario_id: str, repeat: int, role: Literal["agent", "judge"]) -> str:
    """The proxy session of one run's ``role``: from the scenario and repeat, never the run id."""
    return f"{run_key(scenario_id, repeat)}-{role}"


def crossing_cost(crossing: Crossing) -> CrossingCost:
    """Cost and latency of a live crossing, priced from its OpenAI ``usage``."""
    model = _model(crossing)
    usage = openai_usage(_mapping(crossing.response.get("usage")))
    cost = cost_for(
        "openai",
        model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        default=Decimal(0),
    )
    return CrossingCost(cost_usd=cost, priced=has_price(model), latency_ms=crossing.latency_ms)


def llm_step(crossing: Crossing, cost: CrossingCost, index: int) -> Step:
    """The ``llm_call`` trace step of an agent crossing, with its recorded cost and latency."""
    usage = openai_usage(_mapping(crossing.response.get("usage")))
    choices = crossing.response.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else {}
    finish = first.get("finish_reason") if isinstance(first, dict) else None
    return Step(
        step_id=f"llm-{crossing.k}",
        type="llm_call",
        timestamp_ns=index,
        duration_ms=cost.latency_ms,
        llm_call=LLMCallStep(
            provider="openai",
            model=_model(crossing),
            prompt_hash=crossing.request_hash.removeprefix("sha256:")[:16],
            prompt_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            cost_usd=cost.cost_usd,
            finish_reason=finish if isinstance(finish, str) else "unknown",
        ),
    )


def _model(crossing: Crossing) -> str:
    for source in (crossing.response, crossing.request):
        if isinstance(model := source.get("model"), str) and model:
            return model
    return "unknown"


def _mapping(value: object) -> dict[str, object] | None:
    return value if isinstance(value, dict) else None


def log_records(path: Path) -> list[JSONObject]:
    """Every record of a proxy session log, in order."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def check_log(
    sid: str, log: Path, missing: Mapping[str, int], recorded: Path | None = None
) -> None:
    """Raise `ReplayDivergenceError` when session ``sid`` diverged or left calls unmade.

    A divergence comes first, since it also leaves recorded calls unmade; the
    ``log`` shows it even when the agent swallowed the proxy's 409. The message
    names any upstream error in the ``recorded`` log: a replay cannot reproduce one.
    """
    note = _upstream_errors(recorded) if recorded is not None else ""
    for record in log_records(log):
        if record.get("kind") == "failure" and record.get("reason") == "divergence":
            parts = record.get("divergence")
            what = ", ".join(map(str, parts)) if isinstance(parts, list) else ""
            raise ReplayDivergenceError(
                f"session {sid!r}: {record['role']} call {record['k']} diverged"
                f" from the recording ({what}){note}"
            )
    if missing:
        raise ReplayDivergenceError(
            f"session {sid!r} never made recorded calls: {dict(missing)}{note}"
        )


def _upstream_errors(path: Path) -> str:
    errors = [
        f"status {r['status']} at {r['role']} call {r['k']}"
        for r in (log_records(path) if path.exists() else [])
        if r.get("kind") == "failure" and r.get("reason") == "upstream"
    ]
    if not errors:
        return ""
    listed = ", ".join(errors)
    return f"; the recording met upstream errors ({listed}), which a replay cannot reproduce"
