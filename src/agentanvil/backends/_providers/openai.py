"""OpenAI Chat Completions wrapper used by `DirectBackend`."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from typing import Any, Literal

import httpx

from agentanvil.backends._providers._base import (
    ProviderClientBase,
    read_json,
    tool_arguments,
)
from agentanvil.backends._providers.stream import openai_stream
from agentanvil.backends.types import LLMResponse, Message, ToolCall, ToolDef, Usage

FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "error"]

_DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAIClient(ProviderClientBase):
    """Thin async wrapper over OpenAI's Chat Completions endpoint."""

    provider = "openai"

    def __init__(
        self, *, api_key: str, base_url: str | None = None, env_proxies: bool = True
    ) -> None:
        super().__init__(
            env_proxies=env_proxies,
            api_key=api_key,
            base_url=base_url or _DEFAULT_BASE_URL,
            default_base_url=_DEFAULT_BASE_URL,
            # A self-hosted server may take no key; an empty `Bearer ` is an illegal header value.
            auth_headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
        )

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float | None,
        max_tokens: int | None,
        tools: list[ToolDef] | None,
        seed: int | None,
        timeout_s: float | None,
    ) -> dict[str, Any]:
        payload = self._payload(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            seed=seed,
            stream=False,
        )
        timeout = httpx.USE_CLIENT_DEFAULT if timeout_s is None else httpx.Timeout(timeout_s)
        response = await self._http.post("/chat/completions", json=payload, timeout=timeout)
        response.raise_for_status()
        return read_json("OpenAI", response)

    async def stream(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float | None,
        max_tokens: int | None,
        tools: list[ToolDef] | None,
        seed: int | None,
    ) -> AsyncIterator[dict[str, Any]]:
        payload = self._payload(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            seed=seed,
            stream=True,
        )
        async with self._http.stream("POST", "/chat/completions", json=payload) as response:
            response.raise_for_status()
            async for chunk in self._iter_sse(response):
                yield chunk

    def normalise(self, raw: dict[str, Any], *, latency_ms: int) -> LLMResponse:
        choice = raw.get("choices", [{}])[0]
        message = choice.get("message", {})
        usage_obj = openai_usage(raw.get("usage"))
        tool_calls = [
            ToolCall(
                id=str(call["id"]),
                name=call["function"]["name"],
                arguments=tool_arguments(
                    "OpenAI", call["function"]["name"], call["function"].get("arguments") or "{}"
                ),
            )
            for call in message.get("tool_calls", []) or []
        ]
        cost, priced = self._cost(str(raw.get("model", "")), usage_obj)
        return LLMResponse(
            content=message.get("content"),
            tool_calls=tool_calls,
            usage=usage_obj,
            finish_reason=_normalise_finish_reason(choice.get("finish_reason")),
            latency_ms=latency_ms,
            cost_usd=cost,
            priced=priced,
            model=str(raw.get("model", "")),
            provider="openai",
            raw=raw,
        )

    def normalise_stream(
        self, chunks: AsyncIterator[dict[str, Any]], *, model: str, start_ns: int
    ) -> AsyncIterator[LLMResponse]:
        return openai_stream(self, chunks, model=model, start_ns=start_ns)

    def _payload(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float | None,
        max_tokens: int | None,
        tools: list[ToolDef] | None,
        seed: int | None,
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [_message_to_openai(m) for m in messages],
            "stream": stream,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = [
                {"type": "function", "function": tool.model_dump()} for tool in tools
            ]
        if seed is not None:
            payload["seed"] = seed
        if stream:
            # Without it a stream reports no usage, so its cost would be zero.
            payload["stream_options"] = {"include_usage": True}
        return payload


def openai_usage(usage: Mapping[str, object] | None) -> Usage:
    """Map an OpenAI ``usage`` object to `Usage`.

    ``completion_tokens`` already counts the reasoning tokens that
    ``completion_tokens_details.reasoning_tokens`` breaks out, so the output
    side keeps only the rest. A missing or ``null`` count is 0.
    """
    fields = usage or {}
    completion = _count(fields, "completion_tokens")
    reasoning = _count(fields.get("completion_tokens_details"), "reasoning_tokens")
    cached = _count(fields.get("prompt_tokens_details"), "cached_tokens")
    return Usage(
        input_tokens=_count(fields, "prompt_tokens"),
        output_tokens=max(0, completion - reasoning),
        reasoning_tokens=reasoning,
        cached_tokens=cached,
    )


def _count(fields: object, key: str) -> int:
    value = fields.get(key) if isinstance(fields, Mapping) else None
    return int(value) if value and isinstance(value, int | float | str) else 0


def _message_to_openai(message: Message) -> dict[str, Any]:
    payload: dict[str, Any] = {"role": message.role}
    if isinstance(message.content, str):
        payload["content"] = message.content
    else:
        payload["content"] = [block.model_dump(exclude_none=True) for block in message.content]
    if message.name is not None:
        payload["name"] = message.name
    if message.tool_call_id is not None:
        payload["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for call in message.tool_calls
        ]
    return payload


def _normalise_finish_reason(reason: str | None) -> FinishReason:
    mapping: dict[str, FinishReason] = {
        "stop": "stop",
        "length": "length",
        "tool_calls": "tool_calls",
        "function_call": "tool_calls",
        "content_filter": "content_filter",
    }
    return mapping.get(reason or "", "stop")


__all__ = ["OpenAIClient"]
