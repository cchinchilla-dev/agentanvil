"""How an evaluation runs and how its runs are named: settings, contract hash and run ids."""

from __future__ import annotations

import hashlib
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentanvil.core.contracts import AgentContract
from agentanvil.record_replay.normalize import canonical_json, digest

_TIMEOUT_FLOOR_MS = 60_000


class PipelineConfig(BaseModel):
    """Repetitions, seed, pass threshold, run timeout, spend cap and pass^k orders of a suite."""

    model_config = ConfigDict(frozen=True)

    repeats: int = Field(default=1, ge=1)
    seed: int = 42
    threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    timeout_ms: int | None = Field(default=None, gt=0)  # None: `default_timeout_ms`
    budget_usd: Decimal | None = Field(default=None, gt=0)  # checked between rounds
    ks: tuple[int, ...] = (1,)

    @model_validator(mode="after")
    def _ks_within_repeats(self) -> PipelineConfig:
        if not self.ks or min(self.ks) < 1 or max(self.ks) > self.repeats:
            raise ValueError(
                f"ks must lie between 1 and repeats={self.repeats}, got {list(self.ks)}"
            )
        return self


def contract_hash(contract: AgentContract) -> str:
    """SHA-256 of the contract as JSON with sorted keys, without the fields left at their default.

    Setting a field to its default value leaves the hash as it was; any other
    change gives another hash.
    """
    return digest(contract.model_dump(mode="json", exclude_defaults=True))


def run_id(contract_hash: str, scenario_id: str, seed: int, repeat: int) -> str:
    """``run_`` and 16 hex characters, the same for the same contract, scenario, seed and repeat."""
    key = canonical_json([contract_hash, scenario_id, seed, repeat])
    return "run_" + hashlib.sha256(key.encode("utf-8", "backslashreplace")).hexdigest()[:16]


def default_timeout_ms(contract: AgentContract) -> int:
    """Twice the contract's ``max_latency_ms``, and never under 60 s."""
    limit = contract.constraints.max_latency_ms
    return _TIMEOUT_FLOOR_MS if limit is None else max(2 * limit, _TIMEOUT_FLOOR_MS)
