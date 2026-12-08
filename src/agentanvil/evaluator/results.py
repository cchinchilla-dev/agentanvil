"""Result models of the objective evaluation (Layer 1)."""

from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, Field

from agentanvil.core.contracts import Severity


class Finding(BaseModel):
    """One thing a check found wrong in a run."""

    ref: str  # the policy, task, tool or constraint it concerns
    message: str
    location: str | None = None  # "response" or the step id where it was found
    severity: Severity | None = None
    matched: str | None = None  # the text a pattern matched, cut to 80 characters


class CheckResult(BaseModel):
    """Outcome of one check.

    A check is not applicable when the contract declares nothing for it or the
    run has nothing to check; it then neither passes nor fails.
    """

    applicable: bool
    findings: list[Finding] = Field(default_factory=list)

    @property
    def passed(self) -> bool | None:
        return not self.findings if self.applicable else None


class ObjectiveResult(BaseModel):
    """Layer 1 of one run: three measurements and four checks against the contract."""

    latency_ms: int
    cost_usd: Decimal
    token_count: int
    tool_usage_correctness: CheckResult
    format_compliance: CheckResult
    policy_violations_rule: CheckResult
    constraint_compliance: CheckResult

    @property
    def score(self) -> float | None:
        """Share of the applicable checks that passed, or ``None`` when none applies.

        Severity does not weigh in: the findings carry it. This is the value of
        `ScoreBreakdown.objective`.
        """
        checks = (
            self.tool_usage_correctness,
            self.format_compliance,
            self.policy_violations_rule,
            self.constraint_compliance,
        )
        passed = [not check.findings for check in checks if check.applicable]
        return sum(passed) / len(passed) if passed else None
