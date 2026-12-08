"""Evaluator — scores an agent run against its contract.

`evaluate_objective` is Layer 1: deterministic checks that need no LLM.
`SingleJudge` is Layer 2: an LLM judge for `llm` policies and judged tasks.
`summarize_repeats` turns the verdicts of repeated runs into pass rate,
pass^k and flaky scenarios.
"""

from agentanvil.evaluator.judge_types import JudgeCall, JudgeResult, JudgeVerdict
from agentanvil.evaluator.llm_judge import SingleJudge
from agentanvil.evaluator.objective import evaluate_objective
from agentanvil.evaluator.repeated import (
    Estimate,
    RepeatedSummary,
    ScenarioRepeats,
    pass_hat_k,
    summarize_repeats,
)
from agentanvil.evaluator.results import CheckResult, Finding, ObjectiveResult

__all__ = [
    "CheckResult",
    "Estimate",
    "Finding",
    "JudgeCall",
    "JudgeResult",
    "JudgeVerdict",
    "ObjectiveResult",
    "RepeatedSummary",
    "ScenarioRepeats",
    "SingleJudge",
    "evaluate_objective",
    "pass_hat_k",
    "summarize_repeats",
]
