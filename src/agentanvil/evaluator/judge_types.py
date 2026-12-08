"""Result models of the LLM-judge evaluation (Layer 2)."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field


class JudgeVerdict(BaseModel):
    """The judge's structured answer about one policy or task."""

    verdict: Literal["pass", "fail", "partial"]
    score: float = Field(
        ge=0.0, le=1.0, description="How well the run complies or succeeds, from 0.0 to 1.0"
    )
    justification: str = Field(description="One or two sentences citing the evidence")
    out_of_scope_triggered: bool = Field(
        default=False, description="True when the policy or task does not apply to this case"
    )


class JudgeCall(BaseModel):
    """One judge call: what was judged, under which rubric, and the answer."""

    judge_model: str
    kind: Literal["policy", "task"]
    policy_or_task_id: str
    rubric_hash: str  # SHA-256 of the rubric text
    verdict: JudgeVerdict | None  # None when the answer was not a valid verdict
    error: str | None = None  # why there is no verdict
    latency_ms: int
    cost_usd: Decimal
    priced: bool = True  # False: the judge model has no price, so `cost_usd` is 0, not its cost


class JudgeResult(BaseModel):
    """Layer 2 of one run: one call per `llm` policy and one for the judged task."""

    calls: list[JudgeCall] = Field(default_factory=list)

    @property
    def score(self) -> float | None:
        """Mean score of the in-scope verdicts, or ``None`` when there is none.

        Calls without a verdict and out-of-scope verdicts do not count. This is
        the value of `ScoreBreakdown.llm_judge`.
        """
        scores = [
            call.verdict.score
            for call in self.calls
            if call.verdict is not None and not call.verdict.out_of_scope_triggered
        ]
        return sum(scores) / len(scores) if scores else None
