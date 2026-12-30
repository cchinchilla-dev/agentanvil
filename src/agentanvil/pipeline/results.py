"""Result models of an evaluation: one outcome per run and the suite around them."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from decimal import Decimal

from pydantic import BaseModel

from agentanvil.core.run_record import RunRecord
from agentanvil.evaluator.judge_types import JudgeResult
from agentanvil.evaluator.repeated import RepeatedSummary
from agentanvil.evaluator.results import ObjectiveResult
from agentanvil.pipeline.config import PipelineConfig


class RunOutcome(BaseModel):
    """One run of one scenario: its record, both evaluation layers and its verdict."""

    record: RunRecord  # `record.score` holds the breakdown and the composite
    objective: ObjectiveResult
    judge: JudgeResult | None  # None without a judge, or when the run errored
    repeat: int
    passed: bool


class SuiteResult(BaseModel):
    """Every run of a suite, the summary of its repeated runs and its verdict."""

    contract_hash: str
    config: PipelineConfig
    runs: list[RunOutcome]
    summary: RepeatedSummary  # over the scored scenarios only
    unscored: list[str] = []  # ids of the scenarios with no task that nothing scored
    cost_usd: Decimal  # the judge's calls and the LLM calls in the traces
    stopped_by_budget: bool  # the spend reached `budget_usd` with rounds left
    passed: bool  # the suite's pass rate reached the threshold

    def judge_errors(self) -> list[str]:
        """Why the judge gave no verdict, call by call, in the runs of the unscored scenarios."""
        return judge_errors(self.runs, self.unscored)


def judge_errors(runs: Sequence[RunOutcome], scenario_ids: Collection[str]) -> list[str]:
    """Why the judge gave no verdict, call by call, in the runs of ``scenario_ids``."""
    return [
        call.error
        for run in runs
        if run.record.scenario.id in scenario_ids and run.judge is not None
        for call in run.judge.calls
        if call.error is not None
    ]


def no_verdict(errors: Sequence[str]) -> str:
    """How many judge calls gave no verdict, and why the first did not."""
    return f"the judge gave no verdict in {len(errors)} calls, the first: {errors[0]}"
