"""Static analysis of an agent's code: its framework, prompts and tools, read without running it."""

from agentanvil.analyzer._tools import extract_tools
from agentanvil.analyzer.ast_walker import analyze_agent, extract_prompts
from agentanvil.analyzer.framework import detect_framework
from agentanvil.analyzer.profile import AgentProfile, Framework, Prompt, Tool

__all__ = [
    "AgentProfile",
    "Framework",
    "Prompt",
    "Tool",
    "analyze_agent",
    "detect_framework",
    "extract_prompts",
    "extract_tools",
]
