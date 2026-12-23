"""LLM backend abstraction.

Every LLM call inside AgentAnvil flows through a concrete `LLMBackend`
implementation. Two of them reach a provider:

- `DirectBackend` (this package) — httpx-only adapter for OpenAI, Anthropic and
  Google. Zero AgentLoom dependency. The portability target.
- `AgentLoomBackend` (this package) — delegates to AgentLoom for resilience,
  observability and budget enforcement. Optional, gated behind the
  ``agentanvil[agentloom]`` extra.
"""

from agentanvil.backends._providers.openai import openai_usage
from agentanvil.backends.base import LLMBackend
from agentanvil.backends.types import (
    ContentBlock,
    LLMResponse,
    Message,
    ToolCall,
    ToolDef,
    Usage,
)

__all__ = [
    "ContentBlock",
    "LLMBackend",
    "LLMResponse",
    "Message",
    "ToolCall",
    "ToolDef",
    "Usage",
    "openai_usage",
]
