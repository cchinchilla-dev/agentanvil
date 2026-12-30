"""The verdict of one run: composite score, threshold and critical findings."""

from __future__ import annotations

from decimal import Decimal

import pytest

from agentanvil.core.contracts import AgentContract, Policy, PolicyCheck, Severity
from agentanvil.evaluator import CheckResult, Finding, ObjectiveResult
from agentanvil.evaluator.judge_types import JudgeCall, JudgeResult, JudgeVerdict
from agentanvil.pipeline import verdict

CONTRACT = AgentContract(
    name="v",
    policies=[
        Policy(id="no-keys", description="No keys.", severity=Severity.CRITICAL),
        Policy(id="polite", description="Be polite.", severity=Severity.LOW),
        Policy(
            id="no-card",
            description="No cards.",
            severity=Severity.CRITICAL,
            check=PolicyCheck.RULE,
            pattern=r"\d{16}",
        ),
    ],
)


def objective(*findings: Finding, applicable: bool = True) -> ObjectiveResult:
    """Four checks; ``findings`` go to the rule-policy check."""
    clean = CheckResult(applicable=applicable)
    return ObjectiveResult(
        latency_ms=10,
        cost_usd=Decimal(0),
        token_count=0,
        tool_usage_correctness=clean,
        format_compliance=clean,
        policy_violations_rule=CheckResult(applicable=applicable, findings=list(findings)),
        constraint_compliance=clean,
    )


def judged(*calls: tuple[str, str, float, bool]) -> JudgeResult:
    """One policy call per (policy id, verdict, score, out of scope)."""
    return JudgeResult(
        calls=[
            JudgeCall(
                judge_model="judge",
                kind="policy",
                policy_or_task_id=ref,
                rubric_hash="sha256:0",
                verdict=JudgeVerdict(
                    verdict=said,  # type: ignore[arg-type]
                    score=score,
                    justification="Because.",
                    out_of_scope_triggered=out,
                ),
                latency_ms=1,
                cost_usd=Decimal(0),
            )
            for ref, said, score, out in calls
        ]
    )


def test_composite_is_the_mean_of_the_scored_layers() -> None:
    score, passed = verdict(
        objective(), judged(("polite", "pass", 0.8, False)), CONTRACT, threshold=0.85, errored=False
    )
    assert (score.objective, score.llm_judge, score.composite) == (1.0, 0.8, 0.9)
    assert passed


def test_without_a_judge_the_objective_layer_decides() -> None:
    score, passed = verdict(objective(), None, CONTRACT, threshold=0.85, errored=False)
    assert (score.llm_judge, score.composite, passed) == (None, 1.0, True)


def test_a_judge_without_in_scope_verdicts_does_not_count() -> None:
    out_of_scope = judged(("polite", "fail", 0.0, True))
    score, passed = verdict(objective(), out_of_scope, CONTRACT, threshold=0.85, errored=False)
    assert (score.llm_judge, score.composite, passed) == (None, 1.0, True)


def test_a_task_with_nothing_applicable_scores_zero_and_fails() -> None:
    score, passed = verdict(
        objective(applicable=False), None, CONTRACT, threshold=0.0, errored=False
    )
    assert (score.objective, score.composite, passed) == (None, 0.0, False)


def test_a_scenario_without_a_task_and_nothing_applicable_passes() -> None:
    score, passed = verdict(
        objective(applicable=False), None, CONTRACT, threshold=0.85, errored=False, tasked=False
    )
    assert (score.objective, score.llm_judge, score.composite, passed) == (None, None, 0.0, True)


def test_a_scenario_without_a_task_that_errored_fails() -> None:
    _, passed = verdict(
        objective(applicable=False), None, CONTRACT, threshold=0.0, errored=True, tasked=False
    )
    assert not passed


def test_a_scenario_without_a_task_and_a_scored_layer_is_held_to_the_threshold() -> None:
    low = judged(("polite", "fail", 0.2, False))
    score, passed = verdict(
        objective(applicable=False), low, CONTRACT, threshold=0.85, errored=False, tasked=False
    )
    assert (score.composite, passed) == (0.2, False)


def test_an_errored_run_scores_zero_and_fails() -> None:
    score, passed = verdict(objective(), None, CONTRACT, threshold=0.0, errored=True)
    assert (score.objective, score.composite, passed) == (1.0, 0.0, False)


@pytest.mark.parametrize(("threshold", "passes"), [(0.9, True), (0.9000001, False)])
def test_the_threshold_is_inclusive(threshold: float, passes: bool) -> None:
    _, passed = verdict(
        objective(),
        judged(("polite", "pass", 0.8, False)),
        CONTRACT,
        threshold=threshold,
        errored=False,
    )
    assert passed is passes


def test_a_critical_rule_finding_fails_a_run_above_the_threshold() -> None:
    leak = Finding(ref="no-card", message="No cards.", severity=Severity.CRITICAL)
    score, passed = verdict(objective(leak), None, CONTRACT, threshold=0.5, errored=False)
    assert score.composite == 0.75
    assert not passed


def test_a_non_critical_finding_only_lowers_the_score() -> None:
    minor = Finding(ref="no-card", message="No cards.", severity=Severity.HIGH)
    score, passed = verdict(objective(minor), None, CONTRACT, threshold=0.5, errored=False)
    assert (score.composite, passed) == (0.75, True)


def test_a_judge_fail_on_a_critical_policy_fails_the_run() -> None:
    calls = judged(("no-keys", "fail", 0.9, False), ("polite", "pass", 1.0, False))
    score, passed = verdict(objective(), calls, CONTRACT, threshold=0.5, errored=False)
    assert score.composite > 0.9
    assert not passed


@pytest.mark.parametrize(
    "call",
    [
        ("polite", "fail", 0.9, False),
        ("no-keys", "partial", 0.9, False),
        ("no-keys", "fail", 0.9, True),
    ],
    ids=["non-critical", "partial", "out-of-scope"],
)
def test_other_judge_verdicts_are_not_critical(call: tuple[str, str, float, bool]) -> None:
    _, passed = verdict(objective(), judged(call), CONTRACT, threshold=0.5, errored=False)
    assert passed


def test_a_composite_that_rounds_just_below_the_threshold_passes() -> None:
    calls = judged(*[("polite", "pass", 0.7, False)] * 3)
    score, passed = verdict(objective(), calls, CONTRACT, threshold=0.85, errored=False)
    assert score.composite < 0.85
    assert passed
