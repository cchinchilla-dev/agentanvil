"""`max_cost_usd` on `AgentLoomBackend`: what is charged, what crosses it and what is refused.

Skipped without the ``agentloom`` extra. Uses the scripted gateway of
`test_agentloom_with_extra`, where each call costs $0.25.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

pytest.importorskip("agentloom")

from agentloom.contracts.stable import ToolCall as LoomToolCall  # noqa: E402

from agentanvil.exceptions import BudgetExceededError  # noqa: E402
from tests.backends.test_agentloom_with_extra import (  # noqa: E402
    HI,
    PRICED,
    SEARCH,
    _answer,
    _backend,
    _Scripted,
)

LIMIT = Decimal("0.4")  # the second call crosses it


async def test_budget_keeps_the_crossing_response_and_refuses_later_calls() -> None:
    provider = _Scripted()
    backend = _backend(provider, max_cost_usd=LIMIT)

    await backend.complete(HI, model=PRICED)
    with pytest.raises(BudgetExceededError) as crossed:
        await backend.complete(HI, model=PRICED)
    with pytest.raises(BudgetExceededError) as refused:
        await backend.complete(HI, model=PRICED)

    assert (crossed.value.limit_usd, crossed.value.spent_usd) == (LIMIT, Decimal("0.5"))
    assert crossed.value.response is not None
    assert crossed.value.response.content == "hello"
    assert refused.value.response is None
    assert len(provider.requests) == 2


async def test_a_stream_that_crosses_the_budget_keeps_its_text() -> None:
    backend = _backend(_Scripted(chunks=["Hel", "lo"]), max_cost_usd=Decimal("0.1"))

    with pytest.raises(BudgetExceededError) as crossed:
        async for _ in backend.stream(HI, model=PRICED):
            pass

    assert crossed.value.response is not None
    assert crossed.value.response.content == "Hello"


async def test_a_tool_stream_closed_after_its_text_is_still_charged() -> None:
    call = LoomToolCall(id="c1", name="search", arguments={})
    provider = _Scripted(_answer("Searching", tool_calls=[call], finish_reason="tool_calls"))
    backend = _backend(provider, max_cost_usd=LIMIT)

    stream = backend.stream(HI, model=PRICED, tools=[SEARCH])
    await anext(stream)
    await stream.aclose()  # type: ignore[attr-defined]

    with pytest.raises(BudgetExceededError):
        await backend.complete(HI, model=PRICED)
    assert len(provider.requests) == 2
