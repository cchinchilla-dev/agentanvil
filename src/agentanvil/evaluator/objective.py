"""Objective evaluation (Layer 1): everything computable from a run without an LLM.

Always on, deterministic and free of IO. It measures latency, cost and tokens
from the trace and runs four checks against the contract: tool-call arguments,
the response format, rule policies and constraints.
"""

from __future__ import annotations

from agentanvil.core.contracts import AgentContract
from agentanvil.core.run_record import RunRecord
from agentanvil.evaluator import _checks
from agentanvil.evaluator.results import ObjectiveResult


def evaluate_objective(record: RunRecord, contract: AgentContract) -> ObjectiveResult:
    """Layer 1 of one run against ``contract``.

    Latency is the trace's duration (the run's own when it was measured, else the
    sum of the step durations), cost the sum of the LLM calls' costs, and tokens
    the prompt, output and reasoning tokens of every LLM call. Raises
    `ContractValidationError` when a JSON Schema or a pattern in the contract is
    invalid.
    """
    trace = record.trace
    calls = [step.llm_call for step in trace.steps if step.llm_call is not None]
    return ObjectiveResult(
        latency_ms=trace.total_duration_ms,
        cost_usd=trace.total_cost_usd,
        token_count=sum(c.prompt_tokens + c.output_tokens + c.reasoning_tokens for c in calls),
        tool_usage_correctness=_checks.tool_usage_correctness(record, contract),
        format_compliance=_checks.format_compliance(record, contract),
        policy_violations_rule=_checks.policy_violations_rule(record, contract),
        constraint_compliance=_checks.constraint_compliance(record, contract),
    )
