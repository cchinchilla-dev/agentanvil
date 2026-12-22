"""AgentLoomBackend — `LLMBackend` over AgentLoom's provider gateway.

AgentLoom brings the resilience (fallback across providers, circuit breaker,
rate limiting), the observability and the budget; this backend translates the
types at the boundary (`_agentloom_adapter`). It needs the
``agentanvil[agentloom]`` extra: without it the module still imports, and
creating the backend raises `ImportError`.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import TYPE_CHECKING

from agentanvil.backends import _agentloom_adapter as adapter
from agentanvil.backends._providers._base import elapsed_ms
from agentanvil.backends.base import LLMBackend
from agentanvil.backends.types import LLMResponse, Message, ToolDef
from agentanvil.exceptions import BackendError, BudgetExceededError

try:
    from agentloom.exceptions import AgentLoomError
    from agentloom.exceptions import BudgetExceededError as LoomBudgetExceededError
    from agentloom.providers.pricing import DEFAULT_PRICING, calculate_cost, price_of
    from agentloom.resilience.budget import BudgetEnforcer
except ImportError:
    _AGENTLOOM_AVAILABLE = False
else:
    _AGENTLOOM_AVAILABLE = True

if TYPE_CHECKING:
    from agentloom.contracts.stable import ProviderResponse
    from agentloom.providers.gateway import ProviderGateway

_MISSING_EXTRA = "AgentLoomBackend requires: pip install 'agentanvil[agentloom]'"


class AgentLoomBackend(LLMBackend):
    """Routes every call through an AgentLoom `ProviderGateway` the caller has set up.

    ``max_cost_usd`` caps what this backend spends, through AgentLoom's
    `BudgetEnforcer`: the call that crosses it raises `BudgetExceededError`
    with its response, and later calls are refused before they reach a
    provider. ``seed``, ``timeout_s`` and ``step_id`` are not forwarded:
    AgentLoom's Anthropic adapter rejects a ``seed``, and its providers set
    their own timeouts. Costs and prices come from AgentLoom's pricing table.
    """

    name = "agentloom"

    def __init__(self, gateway: ProviderGateway, *, max_cost_usd: Decimal | None = None) -> None:
        if not _AGENTLOOM_AVAILABLE:
            raise ImportError(_MISSING_EXTRA)
        self._gateway = gateway
        limit = None if max_cost_usd is None else float(max_cost_usd)
        self._budget = BudgetEnforcer(limit_usd=limit)

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[ToolDef] | None = None,
        seed: int | None = None,  # noqa: ARG002 — not forwarded; see the class docstring
        timeout_s: float | None = None,  # noqa: ARG002 — idem
        step_id: str | None = None,  # noqa: ARG002 — ABC contract; not used by network backends
    ) -> LLMResponse:
        await self._check_budget()
        start = time.monotonic_ns()
        response = await self._complete(messages, model, temperature, max_tokens, tools)
        result = self._to_llm_response(response, model=model, start_ns=start)
        await self._charge(result)
        return result

    async def stream(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[ToolDef] | None = None,
        seed: int | None = None,  # noqa: ARG002 — not forwarded; see the class docstring
    ) -> AsyncIterator[LLMResponse]:
        await self._check_budget()
        start = time.monotonic_ns()
        if tools:
            # AgentLoom's adapters do not assemble streamed tool calls yet (agentloom#174),
            # so a call with tools completes in one piece, as AgentLoom's own steps do. It is
            # charged before the first yield: a caller may close the stream there.
            response = await self._complete(messages, model, temperature, max_tokens, tools)
            full = self._to_llm_response(response, model=model, start_ns=start)
            await self._charge(full)
            if full.content:
                yield adapter.text_delta(
                    full.content,
                    model=full.model,
                    provider=full.provider,
                    latency_ms=full.latency_ms,
                )
        else:
            try:
                chunks = await self._gateway.stream(
                    adapter.to_agentloom_messages(messages),
                    model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                async for chunk in chunks:
                    yield adapter.text_delta(
                        chunk,
                        model=chunks.model or model,
                        provider=chunks.provider,
                        latency_ms=elapsed_ms(start),
                    )
            except AgentLoomError as exc:
                raise BackendError(f"AgentLoom: {exc}") from exc
            full = self._to_llm_response(chunks.to_provider_response(), model=model, start_ns=start)
            # Charged with its text, which `BudgetExceededError` hands back as the partial result.
            await self._charge(full)
        yield full.model_copy(update={"content": None})

    def cost_estimate(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        reasoning_tokens: int = 0,
    ) -> Decimal:
        cost = calculate_cost(model, input_tokens, output_tokens, reasoning_tokens=reasoning_tokens)
        return Decimal(str(cost))

    async def _complete(
        self,
        messages: list[Message],
        model: str,
        temperature: float | None,
        max_tokens: int | None,
        tools: list[ToolDef] | None,
    ) -> ProviderResponse:
        extras = {"agentloom_tools": adapter.to_agentloom_tools(tools)} if tools else {}
        try:
            return await self._gateway.complete(
                adapter.to_agentloom_messages(messages),
                model,
                temperature=temperature,
                max_tokens=max_tokens,
                **extras,
            )
        except AgentLoomError as exc:
            raise BackendError(f"AgentLoom: {exc}") from exc

    def _to_llm_response(
        self, response: ProviderResponse, *, model: str, start_ns: int
    ) -> LLMResponse:
        # The model the provider answered for: the gateway may have resolved an alias.
        priced = price_of(response.model or model, DEFAULT_PRICING) is not None
        return adapter.to_llm_response(
            response, model=model, latency_ms=elapsed_ms(start_ns), priced=priced
        )

    async def _check_budget(self) -> None:
        if not await self._budget.estimate():
            limit = Decimal(str(self._budget.limit_usd))
            raise BudgetExceededError(limit, Decimal(str(self._budget.spent)))

    async def _charge(self, response: LLMResponse) -> None:
        try:
            await self._budget.charge(float(response.cost_usd))
        except LoomBudgetExceededError as exc:
            limit, spent = Decimal(str(exc.budget)), Decimal(str(exc.spent))
            raise BudgetExceededError(limit, spent, response=response) from exc
