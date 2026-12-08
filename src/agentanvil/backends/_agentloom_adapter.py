"""Translation between the backend types of AgentAnvil and those of AgentLoom.

`AgentLoomBackend` hands AgentLoom's gateway the message dicts and tool
definitions it takes, and turns the `ProviderResponse` it returns into an
`LLMResponse`. AgentLoom is imported only for type checking and inside the one
function that builds its objects, so this module loads without the
``agentloom`` extra.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Literal

from agentanvil.backends.types import LLMResponse, Message, ToolCall, ToolDef, Usage
from agentanvil.exceptions import BackendError

if TYPE_CHECKING:
    from agentloom.contracts.stable import ProviderResponse, ToolDefinition

FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "error"]

# Each provider's own stop reason, as AgentLoom passes it on; unknown ones read as "stop".
_FINISH_REASONS: dict[str, FinishReason] = {
    "stop": "stop",
    "end_turn": "stop",
    "stop_sequence": "stop",
    "STOP": "stop",
    "length": "length",
    "max_tokens": "length",
    "MAX_TOKENS": "length",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "tool_use": "tool_calls",
    "content_filter": "content_filter",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
}


def to_agentloom_messages(messages: list[Message]) -> list[dict[str, object]]:
    """The message dicts AgentLoom's gateway takes, shaped like its own conversations.

    ``metadata`` stays behind, as in AgentLoom: providers with strict request
    bodies reject unknown fields. Text blocks are joined; an image or audio
    block raises `BackendError`, since this backend does not send them yet.
    """
    wire: list[dict[str, object]] = []
    for message in messages:
        entry: dict[str, object] = {"role": message.role, "content": _text(message)}
        if message.name:
            entry["name"] = message.name
        if message.tool_call_id:
            entry["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            entry["tool_calls"] = [call.model_dump() for call in message.tool_calls]
        wire.append(entry)
    return wire


def to_agentloom_tools(tools: list[ToolDef]) -> list[ToolDefinition]:
    """AgentLoom's `ToolDefinition` for each tool; its adapters put them in each API's shape."""
    from agentloom.contracts.stable import ToolDefinition

    return [
        ToolDefinition(name=tool.name, description=tool.description, parameters=tool.parameters)
        for tool in tools
    ]


def finish_reason(reason: str | None) -> FinishReason:
    """The canonical finish reason for a provider's own stop reason."""
    return _FINISH_REASONS.get(reason or "", "stop")


def to_llm_response(
    response: ProviderResponse, *, model: str, latency_ms: int, priced: bool
) -> LLMResponse:
    """The `LLMResponse` for a `ProviderResponse`; ``model`` stands in when it names none.

    AgentLoom counts reasoning tokens apart from ``completion_tokens``, as
    `LLMResponse` does, so they map one to one. Its float cost becomes a
    `Decimal` through ``str``, which keeps the digits it printed.
    """
    usage = response.usage
    return LLMResponse(
        content=response.content or None,
        tool_calls=[
            ToolCall(id=call.id, name=call.name, arguments=call.arguments)
            for call in response.tool_calls
        ],
        usage=Usage(
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            reasoning_tokens=usage.reasoning_tokens,
        ),
        finish_reason=finish_reason(response.finish_reason),
        latency_ms=latency_ms,
        cost_usd=Decimal(str(response.cost_usd)),
        priced=priced,
        model=response.model or model,
        provider=response.provider,
        raw=response.raw_response,
    )


def text_delta(text: str, *, model: str, provider: str, latency_ms: int) -> LLMResponse:
    """A streamed text increment; usage, cost and finish reason ride on the last chunk."""
    return LLMResponse(
        content=text,
        usage=Usage(input_tokens=0, output_tokens=0),
        finish_reason="stop",
        latency_ms=latency_ms,
        cost_usd=Decimal(0),
        model=model,
        provider=provider,
    )


def _text(message: Message) -> str:
    if isinstance(message.content, str):
        return message.content
    if any(block.type != "text" for block in message.content):
        raise BackendError(
            "AgentLoomBackend sends text only; send image and audio content with DirectBackend"
        )
    return "".join(block.text or "" for block in message.content)
