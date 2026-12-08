"""Evaluator — scores an agent run against its contract.

`evaluate_objective` is Layer 1: deterministic checks that need no LLM. The
LLM-judge layer is planned.
"""

from agentanvil.evaluator.objective import evaluate_objective
from agentanvil.evaluator.results import CheckResult, Finding, ObjectiveResult

__all__ = ["CheckResult", "Finding", "ObjectiveResult", "evaluate_objective"]
