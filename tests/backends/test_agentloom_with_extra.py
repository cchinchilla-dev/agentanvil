"""`AgentLoomBackend` against a real AgentLoom gateway with a scripted provider.

Skipped without the ``agentloom`` extra. No real API calls: the provider
returns canned `ProviderResponse`s and records what the gateway sends it.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import pytest

pytest.importorskip("agentloom")

from agentloom.contracts.stable import ProviderResponse, TokenUsage, ToolDefinition  # noqa: E402
from agentloom.contracts.stable import ToolCall as LoomToolCall  # noqa: E402
from agentloom.exceptions import ProviderError  # noqa: E402
from agentloom.providers.base import BaseProvider, StreamResponse  # noqa: E402
from agentloom.providers.gateway import ProviderGateway  # noqa: E402
from agentloom.providers.pricing import calculate_cost  # noqa: E402

from agentanvil.backends.agentloom import AgentLoomBackend  # noqa: E402
from agentanvil.backends.types import LLMResponse, Message, ToolCall, ToolDef, Usage  # noqa: E402
from agentanvil.exceptions import BackendError, BudgetExceededError  # noqa: E402

PRICED = "gpt-4o-mini"  # in AgentLoom's pricing table
LOCAL = "local-model"  # not in it
HI = [Message(role="user", content="hi")]
SEARCH = ToolDef(name="search", description="Search", parameters={"type": "object"})


def _answer(content: str = "hello", **fields: Any) -> ProviderResponse:
    usage = TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5)
    defaults: dict[str, Any] = {"usage": usage, "cost_usd": 0.25, "finish_reason": "stop"}
    return ProviderResponse(content=content, model=PRICED, provider="scripted", **defaults | fields)


class _Scripted(BaseProvider):
    """Returns a canned response, streams canned chunks and records each request."""

    name = "scripted"

    def __init__(
        self,
        response: ProviderResponse | None = None,
        chunks: list[str] | None = None,
        error: Exception | None = None,
    ) -> None:
        super().__init__()
        self.response = response or _answer()
        self.chunks = chunks
        self.error = error
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        self.requests.append({"messages": messages, "model": model, **kwargs})
        self.requests[-1] |= {"temperature": temperature, "max_tokens": max_tokens}
        if self.error is not None:
            raise self.error
        return self.response

    async def stream(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> StreamResponse:
        if self.chunks is None:
            return await super().stream(messages, model, temperature, max_tokens, **kwargs)
        sr = StreamResponse(model=model, provider=self.name)

        async def _chunks() -> AsyncIterator[str]:
            for chunk in self.chunks or []:
                yield chunk
            sr.usage = self.response.usage
            sr.cost_usd = self.response.cost_usd
            sr.finish_reason = "stop"

        sr._set_iterator(_chunks())
        return sr


def _backend(provider: _Scripted, **options: Any) -> AgentLoomBackend:
    gateway = ProviderGateway()
    gateway.register(provider, models=[PRICED, LOCAL])
    return AgentLoomBackend(gateway, **options)


async def _collect(backend: AgentLoomBackend, **kwargs: Any) -> list[LLMResponse]:
    return [chunk async for chunk in backend.stream(HI, model=PRICED, **kwargs)]


async def test_agentloom_backend_contract_passes_abc_suite() -> None:
    from tests.backends.test_abc_contract import _assert_backend_contract

    await _assert_backend_contract(_backend(_Scripted()), model=PRICED)


async def test_complete_sends_messages_sampling_and_tools() -> None:
    provider = _Scripted()

    await _backend(provider).complete(
        HI, model=PRICED, temperature=0.3, max_tokens=64, tools=[SEARCH], seed=7
    )

    request = provider.requests[0]
    assert request["messages"] == [{"role": "user", "content": "hi"}]
    assert (request["temperature"], request["max_tokens"]) == (0.3, 64)
    assert request["agentloom_tools"] == [
        ToolDefinition(name="search", description="Search", parameters={"type": "object"})
    ]
    assert "seed" not in request


async def test_complete_maps_the_response_and_prices_from_agentloom() -> None:
    result = await _backend(_Scripted()).complete(HI, model=PRICED)

    assert (result.content, result.provider, result.finish_reason) == ("hello", "scripted", "stop")
    assert result.usage == Usage(input_tokens=3, output_tokens=2)
    assert (result.cost_usd, result.priced) == (Decimal("0.25"), True)


async def test_a_model_without_a_price_is_unpriced() -> None:
    result = await _backend(_Scripted(_answer(cost_usd=0.0))).complete(HI, model=LOCAL)

    assert (result.cost_usd, result.priced) == (Decimal("0.0"), False)


async def test_stream_yields_deltas_then_a_final_chunk() -> None:
    chunks = await _collect(_backend(_Scripted(chunks=["Hel", "lo"])))

    assert [c.content for c in chunks] == ["Hel", "lo", None]
    assert chunks[-1].usage == Usage(input_tokens=3, output_tokens=2)
    assert chunks[-1].cost_usd == Decimal("0.25")


@pytest.mark.parametrize(("text", "contents"), [("", [None]), ("Searching", ["Searching", None])])
async def test_stream_with_tools_completes_in_one_piece(
    text: str, contents: list[str | None]
) -> None:
    call = LoomToolCall(id="c1", name="search", arguments={"q": "x"})
    provider = _Scripted(_answer(text, tool_calls=[call], finish_reason="tool_calls"))

    chunks = await _collect(_backend(provider), tools=[SEARCH])

    assert [c.content for c in chunks] == contents
    assert chunks[-1].tool_calls == [ToolCall(id="c1", name="search", arguments={"q": "x"})]
    assert "agentloom_tools" in provider.requests[0]


async def test_agentloom_errors_raise_backend_error() -> None:
    backend = _backend(_Scripted(error=ProviderError("scripted", "upstream down")))

    with pytest.raises(BackendError, match="upstream down"):
        await backend.complete(HI, model=PRICED)
    with pytest.raises(BackendError, match="upstream down"):
        await _collect(backend)


async def test_budget_keeps_the_crossing_response_and_refuses_later_calls() -> None:
    provider = _Scripted()
    backend = _backend(provider, max_cost_usd=Decimal("0.4"))

    await backend.complete(HI, model=PRICED)
    with pytest.raises(BudgetExceededError) as crossed:
        await backend.complete(HI, model=PRICED)
    with pytest.raises(BudgetExceededError) as refused:
        await backend.complete(HI, model=PRICED)

    assert (crossed.value.limit_usd, crossed.value.spent_usd) == (Decimal("0.4"), Decimal("0.5"))
    assert crossed.value.response is not None
    assert crossed.value.response.content == "hello"
    assert refused.value.response is None
    assert len(provider.requests) == 2


def test_cost_estimate_uses_agentloom_pricing() -> None:
    backend = _backend(_Scripted())

    cost = backend.cost_estimate(PRICED, input_tokens=1000, output_tokens=500)
    with_reasoning = backend.cost_estimate(
        PRICED, input_tokens=1000, output_tokens=500, reasoning_tokens=200
    )

    assert cost == Decimal(str(calculate_cost(PRICED, 1000, 500)))
    assert with_reasoning > cost
