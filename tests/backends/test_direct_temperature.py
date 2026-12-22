"""DirectBackend sends `temperature` only when the caller sets one.

Some models accept no temperature but their own default, so a call that leaves
it unset must not send one. No real API calls: a `httpx.MockTransport` keeps
the payload of each request.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from agentanvil.backends.direct import DirectBackend
from agentanvil.backends.types import Message
from agentanvil.exceptions import BackendError

HI = [Message(role="user", content="hi")]
MODELS = {
    "openai": "gpt-4o-2024-11-20",
    "anthropic": "claude-3-5-sonnet-20241022",
    "google": "gemini-1.5-pro-002",
}
REPLIES: dict[str, dict[str, Any]] = {
    "openai": {
        "model": MODELS["openai"],
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    },
    "anthropic": {
        "model": MODELS["anthropic"],
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    },
    "google": {
        "candidates": [
            {"content": {"parts": [{"text": "ok"}], "role": "model"}, "finishReason": "STOP"}
        ],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
    },
}


def _backend(provider: str, seen: list[dict[str, Any]], status: int = 200) -> DirectBackend:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(status, json=REPLIES[provider])

    backend = DirectBackend(provider, api_key="YOUR_API_KEY_HERE")  # type: ignore[arg-type]
    http = backend._client._http
    backend._client._http = httpx.AsyncClient(
        base_url=http.base_url, headers=http.headers, transport=httpx.MockTransport(handler)
    )
    return backend


async def test_anthropic_omits_temperature_when_unset() -> None:
    seen: list[dict[str, Any]] = []
    await _backend("anthropic", seen).complete(HI, model=MODELS["anthropic"])
    assert "temperature" not in seen[0]


async def test_openai_and_google_omit_temperature_when_unset() -> None:
    openai: list[dict[str, Any]] = []
    google: list[dict[str, Any]] = []
    await _backend("openai", openai).complete(HI, model=MODELS["openai"])
    await _backend("google", google).complete(HI, model=MODELS["google"])
    assert "temperature" not in openai[0]
    assert "generationConfig" not in google[0]


@pytest.mark.parametrize("provider", list(MODELS))
async def test_explicit_temperature_is_sent(provider: str) -> None:
    seen: list[dict[str, Any]] = []
    await _backend(provider, seen).complete(HI, model=MODELS[provider], temperature=0.0)
    sent = seen[0]["generationConfig"] if provider == "google" else seen[0]
    assert sent["temperature"] == 0.0


async def test_google_sends_max_tokens_without_temperature() -> None:
    seen: list[dict[str, Any]] = []
    await _backend("google", seen).complete(HI, model=MODELS["google"], max_tokens=64)
    assert seen[0]["generationConfig"] == {"maxOutputTokens": 64}


@pytest.mark.parametrize("provider", list(MODELS))
async def test_stream_omits_temperature_when_unset(provider: str) -> None:
    seen: list[dict[str, Any]] = []
    with pytest.raises(BackendError):
        async for _ in _backend(provider, seen, status=400).stream(HI, model=MODELS[provider]):
            pass
    assert "temperature" not in seen[0]
    assert "temperature" not in seen[0].get("generationConfig", {})
