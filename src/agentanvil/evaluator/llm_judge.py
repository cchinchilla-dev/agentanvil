"""LLM-judge evaluation (Layer 2): a judge model gives a structured verdict per call.

0.2 ships a single judge; the judge panel will compose several `SingleJudge`.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import ValidationError

from agentanvil.backends.base import LLMBackend
from agentanvil.backends.types import LLMResponse, Message, ToolDef
from agentanvil.core.contracts import AgentContract, Policy, PolicyCheck, Task
from agentanvil.core.models import OracleType
from agentanvil.core.run_record import RunRecord
from agentanvil.evaluator import _rubrics
from agentanvil.evaluator.judge_types import JudgeCall, JudgeResult, JudgeVerdict

_JUDGED_ORACLES = (OracleType.LLM, OracleType.HYBRID)


def _verdict_schema() -> dict[str, Any]:
    # Only keywords every provider accepts in a tool schema: no titles or defaults.
    properties = JudgeVerdict.model_json_schema()["properties"]
    for prop in properties.values():
        prop.pop("title", None)
        prop.pop("default", None)
    return {"type": "object", "properties": properties, "required": list(properties)}


_VERDICT_TOOL = ToolDef(
    name=_rubrics.VERDICT_TOOL,
    description="Submit your verdict on the case.",
    parameters=_verdict_schema(),
)


class SingleJudge:
    """One judge model behind an `LLMBackend`.

    The rubric goes as the system message and the run as the user message.
    The judge answers through the submit_verdict tool, or with a JSON object as
    its whole text; anything else gives a call without a verdict and the reason
    in ``error``. Backend errors propagate. Calls carry no ``step_id``: a replay
    matches them by the request, which holds the rubric and the case.

    ``temperature=None`` leaves the judge model's own default, which every model
    accepts; pass ``temperature=0.0`` for less variance on models that take it.
    """

    def __init__(
        self,
        backend: LLMBackend,
        model: str,
        *,
        temperature: float | None = None,
        seed: int = 42,
    ) -> None:
        self.backend = backend
        self.model = model
        self.temperature = temperature
        self.seed = seed

    async def evaluate(self, record: RunRecord, contract: AgentContract) -> JudgeResult:
        """Every `check: llm` policy, then the scenario's task if its oracle is llm or hybrid."""
        calls = [
            await self.evaluate_policy(policy, record)
            for policy in contract.policies
            if policy.check is PolicyCheck.LLM
        ]
        task = next((t for t in contract.tasks if t.id == record.scenario.task_id), None)
        if task is not None and task.oracle in _JUDGED_ORACLES:
            calls.append(await self.evaluate_task(task, record))
        return JudgeResult(calls=calls)

    async def evaluate_policy(self, policy: Policy, record: RunRecord) -> JudgeCall:
        return await self._judge("policy", policy.id, _rubrics.policy_rubric(policy), record)

    async def evaluate_task(self, task: Task, record: RunRecord) -> JudgeCall:
        return await self._judge("task", task.id, _rubrics.task_rubric(task), record)

    async def _judge(
        self, kind: Literal["policy", "task"], target_id: str, rubric: str, record: RunRecord
    ) -> JudgeCall:
        response = await self.backend.complete(
            [
                Message(role="system", content=rubric),
                Message(role="user", content=_rubrics.render_case(record)),
            ],
            model=self.model,
            temperature=self.temperature,
            seed=self.seed,
            tools=[_VERDICT_TOOL],
        )
        verdict, error = _parse(response)
        return JudgeCall(
            judge_model=response.model,
            kind=kind,
            policy_or_task_id=target_id,
            rubric_hash=_rubrics.rubric_hash(rubric),
            verdict=verdict,
            error=error,
            latency_ms=response.latency_ms,
            cost_usd=response.cost_usd,
            priced=response.priced,
        )


def _parse(response: LLMResponse) -> tuple[JudgeVerdict | None, str | None]:
    """The verdict from the tool call, else from the text as JSON; never by pattern."""
    calls = [call for call in response.tool_calls if call.name == _rubrics.VERDICT_TOOL]
    try:
        if calls:
            return JudgeVerdict.model_validate(calls[0].arguments), None
        if response.content:
            return JudgeVerdict.model_validate_json(response.content), None
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "the answer"
        return None, f"invalid verdict at {where}: {first['msg']}"
    return None, "no verdict: the judge called no tool and returned no text"
