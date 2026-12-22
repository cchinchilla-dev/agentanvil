"""DirectBackend bills OpenAI reasoning tokens once.

OpenAI's `completion_tokens` already counts the reasoning tokens that
`completion_tokens_details.reasoning_tokens` breaks out. No real API calls: a
`httpx.MockTransport` serves the response and the pricing table is patched,
so the expected costs do not move when `pricing.yaml` is refreshed.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import httpx
import pytest

from agentanvil.backends import pricing
from agentanvil.backends._providers.openai import openai_usage
from agentanvil.backends.direct import DirectBackend
from agentanvil.backends.types import Message, Usage

MODEL = "o3-mini-2025-01-31"
HI = [Message(role="user", content="hi")]
USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 100,
    "completion_tokens_details": {"reasoning_tokens": 60},
}
# 1000 input + 40 visible output + 60 reasoning, the last two at the output rate.
BILLED_ONCE = Decimal("0.001540")


@pytest.fixture(autouse=True)
def _prices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pricing, "_TABLE", {"o3-mini": {"input": 0.0011, "output": 0.0044}})


def _backend(response: httpx.Response) -> DirectBackend:
    backend = DirectBackend("openai", api_key="YOUR_API_KEY_HERE")
    http = backend._client._http
    backend._client._http = httpx.AsyncClient(
        base_url=http.base_url,
        headers=http.headers,
        transport=httpx.MockTransport(lambda request: response),
    )
    return backend


def _completion() -> httpx.Response:
    choice = {
        "index": 0,
        "message": {"role": "assistant", "content": "ok"},
        "finish_reason": "stop",
    }
    return httpx.Response(200, json={"model": MODEL, "choices": [choice], "usage": USAGE})


def _stream() -> httpx.Response:
    events: list[dict[str, Any]] = [
        {"model": MODEL, "choices": [{"index": 0, "delta": {"content": "ok"}}]},
        {"model": MODEL, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"model": MODEL, "choices": [], "usage": USAGE},
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


async def test_openai_reasoning_tokens_billed_once() -> None:
    response = await _backend(_completion()).complete(HI, model=MODEL)
    assert response.cost_usd == BILLED_ONCE


async def test_openai_stream_reasoning_tokens_billed_once() -> None:
    chunks = [chunk async for chunk in _backend(_stream()).stream(HI, model=MODEL)]
    assert chunks[-1].cost_usd == BILLED_ONCE


async def test_openai_output_tokens_exclude_reasoning() -> None:
    response = await _backend(_completion()).complete(HI, model=MODEL)
    assert response.usage == Usage(input_tokens=1000, output_tokens=40, reasoning_tokens=60)


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {"completion_tokens_details": None, "prompt_tokens_details": None},
        {"completion_tokens_details": {"reasoning_tokens": None}},
        {"prompt_tokens_details": {"cached_tokens": None}},
        {"prompt_tokens": None},
        {"completion_tokens": None},
    ],
)
def test_openai_usage_reads_null_fields_as_zero(usage: dict[str, Any] | None) -> None:
    assert openai_usage(usage) == Usage(input_tokens=0, output_tokens=0)


def test_openai_usage_clamps_output_at_zero() -> None:
    usage = {"completion_tokens": 10, "completion_tokens_details": {"reasoning_tokens": 25}}
    assert openai_usage(usage) == Usage(input_tokens=0, output_tokens=0, reasoning_tokens=25)
