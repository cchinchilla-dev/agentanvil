"""What the analyzer finds in an agent's code: its framework, prompts, tools and entry point."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Framework(StrEnum):
    LANGGRAPH = "langgraph"
    LANGCHAIN = "langchain"
    CREWAI = "crewai"
    AUTOGEN = "autogen"
    DSPY = "dspy"
    RAW = "raw"  # none of the others, or not sure


class Prompt(BaseModel):
    source_file: str  # relative to the analyzed path, with "/"
    source_line: int
    name: str | None = None  # the variable, attribute or call it was found in
    text: str
    template_vars: list[str] = Field(default_factory=list)  # the `{name}` fields, in order


class Tool(BaseModel):
    source_file: str
    source_line: int
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None  # JSON Schema, when the code says enough


class AgentProfile(BaseModel):
    agent_path: str
    framework: Framework
    prompts: list[Prompt] = Field(default_factory=list)
    tools: list[Tool] = Field(default_factory=list)
    entry_point: str | None = None  # e.g. "agent.py:main"
