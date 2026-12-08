"""The four Layer 1 checks. Each is pure: it reads the run record and the contract, nothing else.

Patterns are regular expressions searched in the response and in each tool
call's arguments (as sorted JSON). An invalid JSON Schema or pattern in the
contract raises `ContractValidationError`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from decimal import Decimal
from typing import Any

from jsonschema import Draft202012Validator, SchemaError
from jsonschema.exceptions import best_match
from jsonschema.validators import validator_for

from agentanvil.core.contracts import AgentContract, PolicyCheck
from agentanvil.core.run_record import RunRecord
from agentanvil.evaluator.results import CheckResult, Finding
from agentanvil.exceptions import ContractValidationError

_MATCH_CHARS = 80


def tool_usage_correctness(record: RunRecord, contract: AgentContract) -> CheckResult:
    """Validate each tool call's arguments against the JSON Schema of its declared tool.

    A call to a tool the contract does not declare, or whose arguments were not
    captured, is not checked.
    """
    schemas = {tool.name: tool.parameters for tool in contract.tools}
    findings: list[Finding] = []
    checked = 0
    for step in record.trace.steps:
        call = step.tool_call
        if call is None or call.arguments is None or call.tool_name not in schemas:
            continue
        checked += 1
        error = _schema_error(call.arguments, schemas[call.tool_name], f"tool {call.tool_name!r}")
        if error is not None:
            findings.append(Finding(ref=call.tool_name, location=step.step_id, message=error))
    return CheckResult(applicable=checked > 0, findings=findings)


def format_compliance(record: RunRecord, contract: AgentContract) -> CheckResult:
    """Check the response against the format of the scenario's task.

    ``output_schema`` needs the response to be JSON that validates against it;
    ``output_pattern`` must match the whole response, surrounding whitespace aside.
    """
    task = next((t for t in contract.tasks if t.id == record.scenario.task_id), None)
    response = record.response
    if task is None or response is None:
        return CheckResult(applicable=False)
    if task.output_schema is None and task.output_pattern is None:
        return CheckResult(applicable=False)
    findings: list[Finding] = []
    if task.output_schema is not None:
        try:
            payload = json.loads(response)
        except json.JSONDecodeError:
            findings.append(Finding(ref=task.id, location="response", message="not valid JSON"))
        else:
            error = _schema_error(payload, task.output_schema, f"task {task.id!r}")
            if error is not None:
                findings.append(Finding(ref=task.id, location="response", message=error))
    if task.output_pattern is not None:
        regex = _compile(task.output_pattern, f"task {task.id!r}")
        if regex.fullmatch(response.strip()) is None:
            message = "does not match the task's output_pattern"
            findings.append(Finding(ref=task.id, location="response", message=message))
    return CheckResult(applicable=True, findings=findings)


def policy_violations_rule(record: RunRecord, contract: AgentContract) -> CheckResult:
    """Search the pattern of each ``check: rule`` policy; every match is a violation.

    Rule policies without a pattern are not checked here.
    """
    policies = [p for p in contract.policies if p.check == PolicyCheck.RULE and p.pattern]
    findings: list[Finding] = []
    for policy in policies:
        regex = _compile(policy.pattern or "", f"policy {policy.id!r}")
        for location, text in _texts(record):
            match = regex.search(text)
            if match is not None:
                findings.append(
                    Finding(
                        ref=policy.id,
                        location=location,
                        message=policy.description,
                        severity=policy.severity,
                        matched=_cut(match.group()),
                    )
                )
    return CheckResult(applicable=bool(policies), findings=findings)


def constraint_compliance(record: RunRecord, contract: AgentContract) -> CheckResult:
    """Check the run against the contract's constraints, for those it declares.

    Latency, cost and tool calls within their bounds, only allowed tools, and no
    forbidden pattern in the response or the tool arguments.
    """
    limits = contract.constraints
    trace = record.trace
    bounds = (limits.max_latency_ms, limits.max_cost_per_interaction_usd, limits.max_tool_calls)
    listed = limits.allowed_tools or limits.forbidden_patterns
    if all(b is None for b in bounds) and not listed:
        return CheckResult(applicable=False)
    findings: list[Finding] = []
    latency = trace.total_duration_ms
    if limits.max_latency_ms is not None and latency > limits.max_latency_ms:
        message = f"latency {latency} ms over {limits.max_latency_ms} ms"
        findings.append(Finding(ref="max_latency_ms", message=message))
    cost_limit = limits.max_cost_per_interaction_usd
    if cost_limit is not None and trace.total_cost_usd > Decimal(str(cost_limit)):
        message = f"cost ${trace.total_cost_usd} over ${cost_limit}"
        findings.append(Finding(ref="max_cost_per_interaction_usd", message=message))
    if limits.max_tool_calls is not None and trace.tool_call_count > limits.max_tool_calls:
        message = f"{trace.tool_call_count} tool calls over {limits.max_tool_calls}"
        findings.append(Finding(ref="max_tool_calls", message=message))
    if limits.allowed_tools:
        for step in trace.steps:
            name = step.tool_call.tool_name if step.tool_call is not None else None
            if name is not None and name not in limits.allowed_tools:
                message = f"tool {name!r} is not allowed"
                findings.append(
                    Finding(ref="allowed_tools", location=step.step_id, message=message)
                )
    for pattern in limits.forbidden_patterns:
        regex = _compile(pattern, "forbidden_patterns")
        for location, text in _texts(record):
            match = regex.search(text)
            if match is not None:
                findings.append(
                    Finding(
                        ref="forbidden_patterns",
                        location=location,
                        message=f"forbidden pattern {pattern!r}",
                        matched=_cut(match.group()),
                    )
                )
    return CheckResult(applicable=True, findings=findings)


def _texts(record: RunRecord) -> Iterator[tuple[str, str]]:
    """The response and each captured tool-call argument set, with where each comes from."""
    if record.response is not None:
        yield "response", record.response
    for step in record.trace.steps:
        if step.tool_call is not None and step.tool_call.arguments is not None:
            yield step.step_id, json.dumps(step.tool_call.arguments, sort_keys=True)


def _schema_error(instance: Any, schema: dict[str, Any], owner: str) -> str | None:
    """The most relevant validation error, or ``None``; the schema's ``$schema`` picks the draft."""
    validator = validator_for(schema, default=Draft202012Validator)
    try:
        validator.check_schema(schema)
    except SchemaError as exc:
        raise ContractValidationError(f"Invalid JSON Schema in {owner}: {exc.message}") from exc
    error = best_match(validator(schema).iter_errors(instance))
    return None if error is None else f"{error.json_path}: {error.message}"


def _compile(pattern: str, owner: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ContractValidationError(f"Invalid pattern in {owner}: {exc}") from exc


def _cut(text: str) -> str:
    return text if len(text) <= _MATCH_CHARS else text[: _MATCH_CHARS - 1] + "…"
