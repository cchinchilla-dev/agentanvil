"""A contract's optional workflow: the steps an agent may take, as a graph for the static checks."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, Field

CostFunction = Callable[[int, int], Decimal]  # USD for an LLM call's input and output tokens


class NodeKind(StrEnum):
    LLM = "llm"
    TOOL = "tool"


class WorkflowNode(BaseModel):
    """One step: an LLM call or a tool call, with the least it can take."""

    id: str
    kind: NodeKind
    tool: str | None = None  # the tool a `tool` step calls
    min_latency_ms: int = Field(default=0, ge=0)
    min_input_tokens: int = Field(default=0, ge=0)
    min_output_tokens: int = Field(default=0, ge=0)


class Workflow(BaseModel):
    """The steps and the moves between them; a run goes from ``start`` to one of ``end``."""

    nodes: list[WorkflowNode]
    edges: list[tuple[str, str]] = Field(default_factory=list)  # (from, to)
    start: str
    end: list[str]
    max_steps: int | None = Field(default=None, ge=1)  # steps a run may take at most
