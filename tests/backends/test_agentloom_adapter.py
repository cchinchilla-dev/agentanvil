"""Translation between AgentAnvil's backend types and AgentLoom's.

The message, finish-reason and text-delta tests run without the ``agentloom``
extra; those that build AgentLoom objects skip when it is not installed.
"""

from __future__ import annotations

import importlib.util
from decimal import Decimal

import pytest

from agentanvil.backends._agentloom_adapter import (
    finish_reason,
    text_delta,
    to_agentloom_messages,
    to_agentloom_tools,
    to_llm_response,
)
from agentanvil.backends.types import ContentBlock, Message, ToolCall, ToolDef, Usage
from agentanvil.exceptions import BackendError

needs_agentloom = pytest.mark.skipif(
    importlib.util.find_spec("agentloom") is None, reason="needs the agentloom extra"
)


def test_messages_keep_role_content_and_tool_fields_and_drop_metadata() -> None:
    call = ToolCall(id="c1", name="search", arguments={"q": "anvil"})
    messages = [
        Message(role="system", content="be brief", metadata={"turn": 0}),
        Message(role="user", content="hi", name="alice"),
        Message(role="assistant", content="", tool_calls=[call]),
        Message(role="tool", content="found it", tool_call_id="c1"),
    ]

    assert to_agentloom_messages(messages) == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi", "name": "alice"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "name": "search", "arguments": {"q": "anvil"}}],
        },
        {"role": "tool", "content": "found it", "tool_call_id": "c1"},
    ]


def test_text_blocks_are_joined() -> None:
    blocks = [ContentBlock(type="text", text="one "), ContentBlock(type="text", text="two")]

    wire = to_agentloom_messages([Message(role="user", content=blocks)])

    assert wire == [{"role": "user", "content": "one two"}]


def test_image_blocks_raise_backend_error() -> None:
    blocks = [ContentBlock(type="image", image_url="https://example.com/a.png")]

    with pytest.raises(BackendError, match="text only"):
        to_agentloom_messages([Message(role="user", content=blocks)])


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("stop", "stop"),
        ("end_turn", "stop"),
        ("STOP", "stop"),
        ("length", "length"),
        ("max_tokens", "length"),
        ("MAX_TOKENS", "length"),
        ("tool_calls", "tool_calls"),
        ("tool_use", "tool_calls"),
        ("content_filter", "content_filter"),
        ("SAFETY", "content_filter"),
        ("something_new", "stop"),
        (None, "stop"),
    ],
)
def test_finish_reason_maps_each_providers_stop_reason(reason: str | None, expected: str) -> None:
    assert finish_reason(reason) == expected


def test_text_delta_carries_text_and_no_usage() -> None:
    delta = text_delta("Hel", model="m", provider="openai", latency_ms=12)

    assert delta.content == "Hel"
    assert delta.usage == Usage(input_tokens=0, output_tokens=0)
    assert delta.cost_usd == Decimal(0)
    assert (delta.model, delta.provider, delta.latency_ms) == ("m", "openai", 12)


@needs_agentloom
def test_tools_become_agentloom_tool_definitions() -> None:
    from agentloom.contracts.stable import ToolDefinition

    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    tool = ToolDef(name="search", description="Search the web", parameters=schema)

    assert to_agentloom_tools([tool]) == [
        ToolDefinition(name="search", description="Search the web", parameters=schema)
    ]


@needs_agentloom
def test_provider_response_maps_to_llm_response() -> None:
    from agentloom.contracts.stable import ProviderResponse, TokenUsage
    from agentloom.contracts.stable import ToolCall as LoomToolCall

    usage = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=17, reasoning_tokens=2)
    response = ProviderResponse(
        content="",
        model="gpt-x-2026",
        provider="openai",
        usage=usage,
        cost_usd=0.1,
        finish_reason="tool_use",
        tool_calls=[LoomToolCall(id="c1", name="search", arguments={"q": "x"}, signature="sig")],
        raw_response={"id": "r1"},
    )

    result = to_llm_response(response, model="gpt-x", latency_ms=40, priced=True)

    assert result.content is None
    assert result.tool_calls == [ToolCall(id="c1", name="search", arguments={"q": "x"})]
    assert result.usage == Usage(input_tokens=10, output_tokens=5, reasoning_tokens=2)
    assert result.finish_reason == "tool_calls"
    assert result.cost_usd == Decimal("0.1")
    assert (result.model, result.provider, result.latency_ms) == ("gpt-x-2026", "openai", 40)
    assert result.priced is True
    assert result.raw == {"id": "r1"}


@needs_agentloom
def test_requested_model_stands_in_when_the_response_names_none() -> None:
    from agentloom.contracts.stable import ProviderResponse

    response = ProviderResponse(content="hi", model="", provider="ollama", finish_reason="stop")

    result = to_llm_response(response, model="llama-local", latency_ms=5, priced=False)

    assert (result.content, result.model, result.priced) == ("hi", "llama-local", False)
    assert result.cost_usd == Decimal("0.0")
