"""Builders of runs for the evaluator tests: steps, a record around them, and its evaluation."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from agentanvil.core.contracts import AgentContract
from agentanvil.core.models import Scenario, ScenarioCategory, ScoreBreakdown
from agentanvil.core.run_record import RunMetadata, RunRecord
from agentanvil.core.traces import LLMCallStep, Step, ToolCallStep, Trace
from agentanvil.evaluator import ObjectiveResult, evaluate_objective


def llm_step(
    step_id: str,
    *,
    duration_ms: int | None = None,
    cost: str = "0",
    prompt_tokens: int = 0,
    output_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> Step:
    return Step(
        step_id=step_id,
        type="llm_call",
        timestamp_ns=0,
        duration_ms=duration_ms,
        llm_call=LLMCallStep(
            provider="openai",
            model="gpt-4o-2024-11-20",
            prompt_hash="abc",
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            cost_usd=Decimal(cost),
            finish_reason="stop",
        ),
    )


def tool_step(
    step_id: str, tool: str, arguments: dict[str, Any] | None, *, duration_ms: int | None = None
) -> Step:
    return Step(
        step_id=step_id,
        type="tool_call",
        timestamp_ns=0,
        duration_ms=duration_ms,
        tool_call=ToolCallStep(tool_name=tool, args_hash="def", success=True, arguments=arguments),
    )


def record(
    contract: AgentContract, *steps: Step, response: str | None = None, task_id: str | None = None
) -> RunRecord:
    return RunRecord(
        run_id="run_1",
        contract_hash="sha256:deadbeef",
        contract=contract,
        scenario=Scenario(
            id="s1",
            input="hi",
            expected_behavior="answers",
            category=ScenarioCategory.HAPPY_PATH,
            task_id=task_id,
        ),
        trace=Trace(run_id="run_1", steps=list(steps)),
        score=ScoreBreakdown(composite=0.0),
        metadata=RunMetadata(
            timestamp_iso="2026-04-10T17:43:00Z",
            agentanvil_version="0.1.1",
            backend="mock",
            runner="subprocess",
            python_version="3.11.10",
            platform="linux-x86_64",
        ),
        response=response,
    )


def evaluate(
    contract: AgentContract, *steps: Step, response: str | None = None, task_id: str | None = None
) -> ObjectiveResult:
    return evaluate_objective(
        record(contract, *steps, response=response, task_id=task_id), contract
    )
