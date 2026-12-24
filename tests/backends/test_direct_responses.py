"""`DirectBackend` keeps the client's timeout and refuses a response it cannot read (#8)."""

from __future__ import annotations

import json
import socket
from typing import Any

import anyio
import httpx
import pytest

from agentanvil.backends import openai_usage, pricing
from agentanvil.backends.direct import DirectBackend
from agentanvil.backends.retry import RetryPolicy
from agentanvil.backends.types import LLMResponse, Message
from agentanvil.exceptions import BackendError, PricingError

HI = [Message(role="user", content="hi")]
MODEL = {
    "openai": "gpt-4o-2024-11-20",
    "anthropic": "claude-haiku-4-5",
    "google": "gemini-2.5-flash",
}
VALID: dict[str, dict[str, Any]] = {
    "openai": {
        "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    },
    "anthropic": {
        "content": [{"type": "text", "text": "hi"}],
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "stop_reason": "end_turn",
    },
    "google": {
        "candidates": [{"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
    },
}


def _reply(provider: str, raw: Any) -> httpx.Response:
    """``raw`` as a 200 body, with the requested model unless it names one; JSON allows NaN."""
    if isinstance(raw, dict):
        raw = {"model": MODEL[provider], **raw}
    return httpx.Response(200, content=json.dumps(raw).encode())


def _backend(provider: str, reply: httpx.Response) -> tuple[DirectBackend, list[httpx.Request]]:
    """A backend without retries whose server always answers ``reply``."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return reply

    backend = DirectBackend(provider, "test", retry=RetryPolicy(max_attempts=1))  # type: ignore[arg-type]
    http = backend._client._http
    backend._client._http = httpx.AsyncClient(
        base_url=http.base_url,
        headers=http.headers,
        timeout=http.timeout,
        transport=httpx.MockTransport(handler),
    )
    return backend, requests


@pytest.mark.parametrize("provider", list(VALID))
async def test_without_a_timeout_the_client_default_applies(provider: str) -> None:
    backend, requests = _backend(provider, _reply(provider, VALID[provider]))
    response = await backend.complete(HI, model=MODEL[provider])
    assert response.content == "hi"
    assert requests[0].extensions["timeout"] == httpx.Timeout(60.0).as_dict()


@pytest.mark.parametrize("provider", list(VALID))
async def test_a_given_timeout_is_used(provider: str) -> None:
    backend, requests = _backend(provider, _reply(provider, VALID[provider]))
    await backend.complete(HI, model=MODEL[provider], timeout_s=5)
    assert requests[0].extensions["timeout"] == httpx.Timeout(5).as_dict()


async def test_a_server_that_never_answers_ends_in_backend_error() -> None:
    with socket.create_server(("127.0.0.1", 0)) as server:  # accepts, never answers
        port = server.getsockname()[1]
        backend = DirectBackend(
            "openai",
            "test",
            base_url=f"http://127.0.0.1:{port}/v1",
            retry=RetryPolicy(max_attempts=1),
            env_proxies=False,
        )
        backend._client._http.timeout = httpx.Timeout(0.2)
        with anyio.fail_after(5), pytest.raises(BackendError, match="could not be reached"):
            await backend.complete(HI, model=MODEL["openai"])
        await backend.aclose()


BODIES = [
    b"",
    b"<html>Bad gateway</html>",
    b"[1, 2]",
    b"null",
    b'"hi"',
    b"\xff\xfe{",
    b'{"choices": ',
]


@pytest.mark.parametrize("provider", list(VALID))
@pytest.mark.parametrize("body", BODIES)
async def test_a_body_that_is_not_a_json_object_is_refused_once(provider: str, body: bytes) -> None:
    reply = httpx.Response(200, content=body, headers={"content-type": "application/json"})
    backend, requests = _backend(provider, reply)
    with pytest.raises(BackendError, match="not JSON|not a JSON object"):
        await backend.complete(HI, model=MODEL[provider])
    assert len(requests) == 1


SHAPES: list[tuple[str, Any]] = [
    ("openai", {"choices": []}),
    ("openai", {"choices": None}),
    ("openai", {"choices": "hi"}),
    ("openai", {"choices": [None]}),
    ("openai", {"choices": [{"message": "hi"}]}),
    ("openai", {"choices": [{"message": {"content": 7}}]}),
    ("openai", {"choices": [{"message": {"content": ["hi"]}}]}),
    ("openai", {"choices": [{"message": {"tool_calls": "hi"}}]}),
    ("openai", {"choices": [{"message": {"tool_calls": [{"id": "1"}]}}]}),
    ("openai", {"choices": [{"message": {"tool_calls": [{"id": "1", "function": {}}]}}]}),
    ("openai", {**VALID["openai"], "usage": {"prompt_tokens": "many"}}),
    ("openai", {**VALID["openai"], "usage": {"prompt_tokens": -5}}),
    ("anthropic", {**VALID["anthropic"], "usage": {"input_tokens": 1, "output_tokens": -1}}),
    ("google", {**VALID["google"], "usageMetadata": {"thoughtsTokenCount": -1}}),
    ("openai", {**VALID["openai"], "usage": {"prompt_tokens": float("inf")}}),
    ("openai", {**VALID["openai"], "usage": {"prompt_tokens": float("nan")}}),
    ("anthropic", {"content": "hi"}),
    ("anthropic", {"content": [None]}),
    ("anthropic", {"content": [{"type": "text", "text": 7}]}),
    ("anthropic", {"content": [{"type": "tool_use"}]}),
    ("anthropic", {**VALID["anthropic"], "usage": "hi"}),
    ("anthropic", {**VALID["anthropic"], "usage": {"input_tokens": "many"}}),
    ("anthropic", {**VALID["anthropic"], "usage": {"input_tokens": None}}),
    ("google", {"candidates": [None]}),
    ("google", {"candidates": "hi"}),
    ("google", {"candidates": [{"content": "hi"}]}),
    ("google", {"candidates": [{"content": {"parts": [None]}}]}),
    ("google", {"candidates": [{"content": {"parts": [{"functionCall": {}}]}}]}),
    ("google", {**VALID["google"], "usageMetadata": {"promptTokenCount": "many"}}),
]


@pytest.mark.parametrize(("provider", "raw"), SHAPES)
async def test_a_response_of_another_shape_is_a_backend_error(provider: str, raw: Any) -> None:
    backend, _ = _backend(provider, _reply(provider, raw))
    with pytest.raises(BackendError, match=f"^{provider} sent a response that AgentAnvil cannot"):
        await backend.complete(HI, model=MODEL[provider])


async def test_a_backend_error_inside_the_response_is_kept_as_it_is() -> None:
    call = {"id": "1", "function": {"name": "lookup", "arguments": "{"}}
    raw = {"choices": [{"message": {"tool_calls": [call]}}]}
    backend, _ = _backend("openai", _reply("openai", raw))
    with pytest.raises(
        BackendError, match="^OpenAI sent arguments for 'lookup' that are not valid"
    ):
        await backend.complete(HI, model=MODEL["openai"])


@pytest.mark.parametrize(
    ("provider", "raw"),
    [
        ("openai", {"choices": [{"message": {"content": None}}]}),
        ("openai", {"choices": [{}]}),
        ("anthropic", {"content": []}),
        ("google", {"candidates": []}),
    ],
)
async def test_a_response_without_text_is_still_read(provider: str, raw: Any) -> None:
    backend, _ = _backend(provider, _reply(provider, raw))
    assert (await backend.complete(HI, model=MODEL[provider])).content is None


@pytest.mark.parametrize("model", ["", "no-such-model"])
async def test_an_unpriced_model_stays_a_pricing_error(model: str) -> None:
    backend, _ = _backend("openai", _reply("openai", {**VALID["openai"], "model": model}))
    with pytest.raises(PricingError, match=f"^No pricing for {model!r}") as raised:
        await backend.complete(HI, model=MODEL["openai"])
    assert isinstance(raised.value, KeyError)


@pytest.mark.parametrize(
    "entry",
    [
        {},
        {"input": 0.1},
        {"input": "free", "output": 0.1},
        {"input": None, "output": 0.1},
        {"input": 0.1, "output": 0.1, "reasoning": "free"},
        {"input": float("inf"), "output": 0.1},
        {"input": float("nan"), "output": 0.1},
    ],
)
def test_a_price_that_is_not_a_number_is_a_pricing_error(entry: dict[str, Any]) -> None:
    table = {"my-model": entry}
    with pytest.raises(PricingError, match="needs a number for input and output"):
        pricing.cost_for("", "my-model", input_tokens=1, output_tokens=1, pricing_table=table)


def _stream(*events: dict[str, Any]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


@pytest.mark.parametrize(
    "last",
    [
        {"model": MODEL["openai"], "choices": [], "usage": {"prompt_tokens": -3}},
        {"model": MODEL["openai"], "choices": "hi", "usage": {"prompt_tokens": 1}},
    ],
)
async def test_a_stream_of_another_shape_is_a_backend_error(last: dict[str, Any]) -> None:
    first = {"model": MODEL["openai"], "choices": [{"index": 0, "delta": {"content": "hi"}}]}
    backend, _ = _backend("openai", _stream(first, last))
    with pytest.raises(BackendError, match="^openai sent a response that AgentAnvil cannot"):
        _ = [chunk async for chunk in backend.stream(HI, model=MODEL["openai"])]


def test_a_recording_with_negative_counts_is_still_read() -> None:
    assert openai_usage({"prompt_tokens": -1, "completion_tokens": 2}).input_tokens == -1
    usage = {"input_tokens": -1, "output_tokens": 1}
    raw = {
        "content": "hi",
        "usage": usage,
        "finish_reason": "stop",
        "latency_ms": 1,
        "cost_usd": "0",
        "model": "m",
    }
    assert LLMResponse.model_validate({**raw, "provider": "openai"}).usage.input_tokens == -1


def test_an_empty_pricing_table_is_used_as_given() -> None:
    assert not pricing.has_price("gpt-4o", pricing_table={})
    with pytest.raises(PricingError, match="No pricing for 'gpt-4o'"):
        pricing.cost_for("", "gpt-4o", input_tokens=1, output_tokens=1, pricing_table={})
