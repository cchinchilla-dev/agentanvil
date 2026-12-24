"""Shared provider client scaffolding extracted from the per-vendor modules.

Each concrete provider (`OpenAIClient`, `AnthropicClient`, `GoogleClient`)
inherits from `ProviderClientBase` to share:

- `httpx.AsyncClient` lifecycle and default timeout.
- Server-Sent-Events (SSE) line iteration helper.
- The text-delta chunk every streaming normaliser yields.
- The check that a tool call's arguments are a JSON object.
- The cost of a call, zero for an unpriced model behind a custom `base_url`.
- Provider name field used by `DirectBackend`.

Vendor-specific concerns (auth header shape, payload encoding, response
normalisation) stay in the per-provider module.
"""

from __future__ import annotations

import abc
import json
import time
from collections.abc import AsyncIterator, Mapping
from decimal import Decimal
from typing import Any

import httpx

from agentanvil.backends.pricing import cost_for, has_price
from agentanvil.backends.types import LLMResponse, Message, ToolDef, Usage
from agentanvil.exceptions import BackendError

_DEFAULT_TIMEOUT_S = 60.0


class ProviderClientBase(abc.ABC):
    """Shared httpx scaffolding + abstract surface every vendor client implements."""

    provider: str = ""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        default_base_url: str,
        auth_headers: Mapping[str, str] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout_s: float = _DEFAULT_TIMEOUT_S,
        env_proxies: bool = True,
    ) -> None:
        self._api_key = api_key
        self._base_url = (base_url or default_base_url).rstrip("/")
        # httpx compares hosts without case and drops the scheme's default port.
        self._custom_base_url = httpx.URL(self._base_url) != httpx.URL(default_base_url.rstrip("/"))
        headers: dict[str, str] = {}
        if auth_headers:
            headers.update(auth_headers)
        if extra_headers:
            headers.update(extra_headers)
        self._http = httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout_s),
            # An explicit transport ignores HTTP(S)_PROXY and keeps SSL_CERT_FILE.
            transport=None if env_proxies else httpx.AsyncHTTPTransport(),
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    async def aclose(self) -> None:
        await self._http.aclose()

    @staticmethod
    async def _iter_sse(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
        """Yield decoded JSON payloads from a `data: ` SSE stream.

        Stops on the canonical `[DONE]` sentinel. Lines that do not start with
        `data: ` are ignored (keep-alives, comments).
        """
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[len("data: ") :]
            if payload == "[DONE]":
                return
            yield json.loads(payload)

    def _cost(self, model: str, usage: Usage) -> tuple[Decimal, bool]:
        """The call's cost and whether its model has a price.

        A model missing from the pricing table costs 0 behind a custom
        ``base_url``: a self-hosted server (vLLM, SGLang, Ollama) has no list
        price. Against the vendor's API it raises `PricingError`, since there the
        gap is in ``pricing.yaml``. A malformed entry raises either way.
        """
        if self._custom_base_url and not has_price(model):
            return Decimal(0), False
        cost = cost_for(
            self.provider,
            model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.reasoning_tokens,
        )
        return cost, True

    def _text_delta(
        self, text: str, *, model: str, raw: dict[str, Any], start_ns: int
    ) -> LLMResponse:
        """A streamed text increment; usage, cost and finish reason ride on the last chunk."""
        return LLMResponse(
            content=text,
            usage=Usage(input_tokens=0, output_tokens=0),
            finish_reason="stop",
            latency_ms=elapsed_ms(start_ns),
            cost_usd=Decimal(0),
            model=model,
            provider=self.provider,
            raw=raw,
        )

    @abc.abstractmethod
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
        """Issue a non-streaming completion. Returns the raw vendor response."""

    @abc.abstractmethod
    def stream(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float | None,
        max_tokens: int | None,
        tools: list[ToolDef] | None,
        seed: int | None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Issue a streaming completion. Yields raw vendor SSE chunks."""

    @abc.abstractmethod
    def normalise(self, raw: dict[str, Any], *, latency_ms: int) -> LLMResponse:
        """Convert a raw vendor response into the canonical `LLMResponse`."""

    @abc.abstractmethod
    def normalise_stream(
        self, chunks: AsyncIterator[dict[str, Any]], *, model: str, start_ns: int
    ) -> AsyncIterator[LLMResponse]:
        """Turn raw SSE chunks into text deltas plus one final chunk.

        Each text increment is yielded as it arrives. The final chunk has
        ``content=None`` and carries the assembled ``tool_calls``, the usage,
        the cost and the real ``finish_reason``. A vendor error event, a stream
        with no events and tool-call arguments cut off mid-JSON or not an
        object raise `BackendError` instead of ending with an empty or broken
        answer.
        ``model`` (the requested one) stands in until a chunk names it.
        """


def elapsed_ms(start_ns: int) -> int:
    return (time.monotonic_ns() - start_ns) // 1_000_000


def read_json(provider: str, response: httpx.Response) -> dict[str, Any]:
    """A response body as a JSON object; anything else is a `BackendError`, without a retry."""
    try:
        body = response.json()
    except ValueError as exc:
        raise BackendError(f"{provider} sent a response that is not JSON") from exc
    if not isinstance(body, dict):
        raise BackendError(f"{provider} sent a response that is not a JSON object")
    return body


def tool_arguments(provider: str, tool: str, arguments: Any) -> dict[str, Any]:
    """A tool call's arguments (JSON text or parsed); anything but an object is a `BackendError`."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise BackendError(
                f"{provider} sent arguments for {tool!r} that are not valid JSON"
            ) from exc
    if not isinstance(arguments, dict):
        raise BackendError(f"{provider} sent arguments for {tool!r} that are not a JSON object")
    return arguments
