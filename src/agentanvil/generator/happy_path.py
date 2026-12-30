"""One scenario per input a task lists, expected to do what the task describes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentanvil.core.contracts import AgentContract
from agentanvil.pipeline.scenarios import default_scenarios

if TYPE_CHECKING:
    from agentanvil.generator.generate import Candidates


def happy_paths(contract: AgentContract) -> Candidates:
    """The scenarios `default_scenarios` gives, each covering its task; none without inputs."""
    if not any(task.inputs for task in contract.tasks):
        return []
    return [(s.task_id or "", s.task_id or "", s) for s in default_scenarios(contract)]
