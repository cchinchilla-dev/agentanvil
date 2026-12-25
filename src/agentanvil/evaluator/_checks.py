"""The four Layer 1 checks. Each is pure: it reads the run record and the contract, nothing else.

Patterns are regular expressions searched in the response and in each tool
call's arguments: first in each of their strings, keys included, then in the
whole as sorted JSON, for a pattern such as `"amount": \\d+`. A `$ref` in a JSON
Schema resolves only inside that schema, never over the network. An invalid JSON
Schema, `$ref` or pattern in the contract raises `ContractValidationError`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from decimal import Decimal
from typing import TYPE_CHECKING, Any, NoReturn

from jsonschema import Draft202012Validator, SchemaError, ValidationError
from jsonschema.exceptions import best_match
from jsonschema.validators import validator_for
from referencing import Registry
from referencing.exceptions import Unresolvable

from agentanvil.core.contracts import AgentContract, PolicyCheck
from agentanvil.core.run_record import RunRecord
from agentanvil.evaluator.results import CheckResult, Finding
from agentanvil.exceptions import ContractValidationError

if TYPE_CHECKING:
    from jsonschema.protocols import Validator
    from referencing.jsonschema import SchemaRegistry

_MATCH_CHARS = 80
_LOCAL_REFS: SchemaRegistry = Registry()


def tool_usage_correctness(record: RunRecord, contract: AgentContract) -> CheckResult:
    """Validate each tool call's arguments against the JSON Schema of its declared tool.

    A call to a tool the contract does not declare, or whose arguments were not
    captured, is not checked. Each of the ``required_tools`` of the scenario's
    task that the run never calls is a finding.
    """
    validators = {t.name: _validator(t.parameters, f"tool {t.name!r}") for t in contract.tools}
    findings: list[Finding] = []
    checked = 0
    for step in record.trace.steps:
        call = step.tool_call
        if call is None or call.arguments is None or call.tool_name not in validators:
            continue
        checked += 1
        owner = f"tool {call.tool_name!r}"
        error = _schema_error(call.arguments, validators[call.tool_name], owner)
        if error is not None:
            findings.append(Finding(ref=call.tool_name, location=step.step_id, message=error))
    task = next((t for t in contract.tasks if t.id == record.scenario.task_id), None)
    required = [] if task is None else list(dict.fromkeys(task.required_tools))
    called = {s.tool_call.tool_name for s in record.trace.steps if s.tool_call is not None}
    findings += [
        Finding(ref=name, message="required tool not called")
        for name in required
        if name not in called
    ]
    return CheckResult(applicable=checked > 0 or bool(required), findings=findings)


def format_compliance(record: RunRecord, contract: AgentContract) -> CheckResult:
    """Check the response against the format of the scenario's task.

    ``output_schema`` needs the response to be JSON that validates against it;
    ``output_pattern`` must match the whole response, surrounding whitespace aside.
    """
    task = next((t for t in contract.tasks if t.id == record.scenario.task_id), None)
    if task is None or (task.output_schema is None and task.output_pattern is None):
        return CheckResult(applicable=False)
    owner = f"task {task.id!r}"
    validator = None if task.output_schema is None else _validator(task.output_schema, owner)
    regex = None if task.output_pattern is None else _compile(task.output_pattern, owner)
    response = record.response
    if response is None:
        return CheckResult(applicable=False)
    findings: list[Finding] = []
    if validator is not None:
        try:
            payload = json.loads(response, parse_constant=_reject_constant)
        except ValueError:
            findings.append(Finding(ref=task.id, location="response", message="not valid JSON"))
        else:
            error = _schema_error(payload, validator, owner)
            if error is not None:
                findings.append(Finding(ref=task.id, location="response", message=error))
    if regex is not None and regex.fullmatch(response.strip()) is None:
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
        for location, matched in _matches(regex, record):
            findings.append(
                Finding(
                    ref=policy.id,
                    location=location,
                    message=policy.description,
                    severity=policy.severity,
                    matched=matched,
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
    for number, pattern in enumerate(limits.forbidden_patterns, start=1):
        regex = _compile(pattern, "forbidden_patterns")
        for location, matched in _matches(regex, record):
            findings.append(
                Finding(
                    ref="forbidden_patterns",
                    location=location,
                    message=f"matches forbidden pattern {number}",
                    matched=matched,
                )
            )
    return CheckResult(applicable=True, findings=findings)


def _matches(regex: re.Pattern[str], record: RunRecord) -> Iterator[tuple[str, str]]:
    """Where ``regex`` matches, with the first text it matches there: once per place."""
    for location, texts in _texts(record):
        match = next(filter(None, map(regex.search, texts)), None)
        if match is not None:
            yield location, _cut(match.group())


def _texts(record: RunRecord) -> Iterator[tuple[str, list[str]]]:
    """The response and each captured tool-call argument set, with where each comes from.

    JSON writes a quote or a line break as an escape, which a pattern would miss, so
    the strings of the arguments come before their JSON.
    """
    if record.response is not None:
        yield "response", [record.response]
    for step in record.trace.steps:
        if step.tool_call is not None and step.tool_call.arguments is not None:
            arguments = step.tool_call.arguments
            text = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
            yield step.step_id, [*sorted(_strings(arguments)), text]


def _validator(schema: dict[str, Any], owner: str) -> Validator:
    """A validator of the draft the schema's ``$schema`` names, with no remote ``$ref``."""
    cls = validator_for(schema, default=Draft202012Validator)
    try:
        cls.check_schema(schema)
    except SchemaError as exc:
        raise ContractValidationError(f"Invalid JSON Schema in {owner}: {exc.message}") from exc
    return cls(schema, registry=_LOCAL_REFS)


def _schema_error(instance: Any, validator: Validator, owner: str) -> str | None:
    """Where the most relevant validation error is and the rule it breaks, or ``None``.

    The value itself is left out, and a key that the schema does not name is a ``*``
    in the path: a report may be public, and the run record holds both.
    """
    try:
        error = best_match(validator.iter_errors(instance))
    except Unresolvable as exc:
        raise ContractValidationError(f"Unresolvable $ref in {owner}: {exc}") from exc
    if error is None:
        return None
    named = set(_strings(validator.schema))
    path = [p if isinstance(p, int) or p in named else "*" for p in error.absolute_path]
    where = ValidationError("", path=path).json_path
    if error.validator == "required":
        return f"{where}: {error.message}"  # names a property of the schema
    if error.validator is None:
        # a `false` schema, for which jsonschema gives the path of the parent
        return f"{where}: holds a value that is not allowed"
    rule = json.dumps(error.validator_value, ensure_ascii=False, default=str)
    return f'{where}: breaks "{error.validator}": {_cut(rule)}'


def _strings(document: Any) -> Iterator[str]:
    """Every string in a JSON document, keys included, however deep it nests."""
    pending = [document]
    while pending:
        node = pending.pop()
        if isinstance(node, str):
            yield node
        elif isinstance(node, dict):
            pending += [*node, *node.values()]
        elif isinstance(node, list):
            pending += node


def _reject_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is not valid JSON")


def _compile(pattern: str, owner: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ContractValidationError(f"Invalid pattern in {owner}: {exc}") from exc


def _cut(text: str) -> str:
    return text if len(text) <= _MATCH_CHARS else text[: _MATCH_CHARS - 1] + "…"
