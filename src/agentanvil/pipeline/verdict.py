"""The verdict of one run: its score breakdown and whether it passes."""

from __future__ import annotations

import math

from agentanvil.core.contracts import AgentContract, Severity
from agentanvil.core.models import ScoreBreakdown
from agentanvil.evaluator.judge_types import JudgeResult
from agentanvil.evaluator.results import ObjectiveResult


def verdict(
    objective: ObjectiveResult,
    judge: JudgeResult | None,
    contract: AgentContract,
    *,
    threshold: float,
    errored: bool,
    tasked: bool = True,
) -> tuple[ScoreBreakdown, bool]:
    """Score breakdown of one run and whether it passes.

    The composite is the mean of the layers that have a score, objective and
    judge; with none, it is 0.0. A run passes when its composite reaches
    ``threshold`` (see `reaches`) and it has no critical finding: a rule finding
    of critical severity, or a judge ``fail`` on a critical policy. With no layer
    scored, a run of a task (``tasked``) fails, and a run of a scenario with no
    task passes: it ran without failing. An errored run, one with an error step,
    fails with a composite of 0.0.
    """
    judged = judge.score if judge is not None else None
    layers = [score for score in (objective.score, judged) if score is not None]
    composite = sum(layers) / len(layers) if layers and not errored else 0.0
    breakdown = ScoreBreakdown(objective=objective.score, llm_judge=judged, composite=composite)
    passed = (
        not errored
        and (reaches(composite, threshold) if layers else not tasked)
        and not _critical(objective, judge, contract)
    )
    return breakdown, passed


def reaches(value: float, threshold: float) -> bool:
    """Whether ``value`` is at least ``threshold``, up to float rounding.

    A mean such as (1.0 + 0.7) / 2 lands on 0.8499999999999999, so a value at
    most 1e-9 below the threshold counts as reaching it.
    """
    return value >= threshold or math.isclose(value, threshold, rel_tol=0.0, abs_tol=1e-9)


def _critical(
    objective: ObjectiveResult, judge: JudgeResult | None, contract: AgentContract
) -> bool:
    checks = (
        objective.tool_usage_correctness,
        objective.format_compliance,
        objective.policy_violations_rule,
        objective.constraint_compliance,
    )
    if any(f.severity == Severity.CRITICAL for check in checks for f in check.findings):
        return True
    if judge is None:
        return False
    critical = {p.id for p in contract.policies if p.severity == Severity.CRITICAL}
    return any(
        call.kind == "policy"
        and call.policy_or_task_id in critical
        and call.verdict is not None
        and call.verdict.verdict == "fail"
        and not call.verdict.out_of_scope_triggered
        for call in judge.calls
    )
