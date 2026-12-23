"""Suites for the report tests: a scripted agent, and a judge that answers what it is told."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from agentanvil.backends.types import LLMResponse, Message, ToolCall, Usage
from agentanvil.core.contracts import AgentContract
from agentanvil.core.models import Scenario, ScenarioCategory
from agentanvil.evaluator import SingleJudge
from agentanvil.pipeline import PipelineConfig, SuiteResult, run_scenarios
from agentanvil.runner import RunnerResult
from tests.backends.mock_backend import FakeBackend
from tests.pipeline.fakes import FakeRunner


class Judge(FakeBackend):
    """Fails every case with ``justification``."""

    name = "scripted"

    def __init__(self, justification: str) -> None:
        super().__init__()
        self._justification = justification

    async def complete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        verdict = {"verdict": "fail", "score": 0.1, "justification": self._justification}
        return LLMResponse(
            content=None,
            tool_calls=[ToolCall(id="call_1", name="submit_verdict", arguments=verdict)],
            usage=Usage(input_tokens=1, output_tokens=1),
            finish_reason="tool_calls",
            latency_ms=1,
            cost_usd=Decimal("0.0000001"),
            model=str(kwargs["model"]),
            provider="scripted",
        )


async def run_suite(
    contract: dict[str, Any],
    answer: RunnerResult,
    *,
    ids: tuple[str, ...] = ("s1",),
    task_id: str | None = None,
    justification: str | None = None,
    config: PipelineConfig | None = None,
) -> SuiteResult:
    """A suite where the agent always gives ``answer``; judged only with a ``justification``."""
    scenarios = [
        Scenario(
            id=sid,
            input="hi",
            expected_behavior="answers",
            category=ScenarioCategory.HAPPY_PATH,
            task_id=task_id,
        )
        for sid in ids
    ]
    judge = None if justification is None else SingleJudge(Judge(justification), "judge")
    return await run_scenarios(
        AgentContract.model_validate_json(json.dumps(contract)),
        scenarios,
        Path("agent.py"),
        runner=FakeRunner(answer),
        judge=judge,
        config=config,
    )
