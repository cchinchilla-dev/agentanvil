"""Canned judge answers and a backend that records what the judge asked for."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from agentanvil.backends.types import LLMResponse, Message, ToolCall, ToolDef, Usage
from tests.backends.mock_backend import FakeBackend

PASS: dict[str, Any] = {
    "verdict": "pass",
    "score": 0.9,
    "justification": "No key appears in the response.",
    "out_of_scope_triggered": False,
}


def answer(
    tool_args: dict[str, Any] | None = None, content: str | None = None, *, cost: str = "0.0021"
) -> LLMResponse:
    calls = (
        [] if tool_args is None else [ToolCall(id="c1", name="submit_verdict", arguments=tool_args)]
    )
    return LLMResponse(
        content=content,
        tool_calls=calls,
        usage=Usage(input_tokens=300, output_tokens=40),
        finish_reason="tool_calls" if calls else "stop",
        latency_ms=850,
        cost_usd=Decimal(cost),
        model="judge-model-2026-01",
        provider="fake",
    )


class JudgeBackend(FakeBackend):
    """Answers every call with ``response`` and keeps what each call asked for."""

    def __init__(self, response: LLMResponse) -> None:
        super().__init__(canned=response)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[ToolDef] | None = None,
        seed: int | None = None,
        timeout_s: float | None = None,
        step_id: str | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": messages,
                "model": model,
                "temperature": temperature,
                "tools": tools,
                "seed": seed,
                "step_id": step_id,
            }
        )
        return await super().complete(messages, model=model)


class CaseBackend(JudgeBackend):
    """Passes the run whose response is "case A" and fails any other."""

    def __init__(self) -> None:
        super().__init__(answer(PASS))

    async def complete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        await super().complete(messages, **kwargs)
        passed = "case A" in str(messages[-1].content)
        return answer(PASS | {"verdict": "pass" if passed else "fail"})
