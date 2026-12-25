"""Static checks of an `AgentContract`, at load time: what no run could score as the contract means.

`check_contract` never raises. Each problem is a `Diagnostic`: ``fatal`` when the
contract contradicts itself or cannot be scored, ``warning`` when part of it would be
ignored or names a tool it does not declare, and ``info`` for a default worth knowing.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterator
from enum import StrEnum

from jsonschema import Draft202012Validator, SchemaError
from jsonschema.validators import validator_for
from pydantic import BaseModel, Field

from agentanvil.core.contracts import AgentContract, PolicyCheck
from agentanvil.core.models import OracleType


class DiagnosticLevel(StrEnum):
    FATAL = "fatal"
    WARNING = "warning"
    INFO = "info"


class Diagnostic(BaseModel):
    level: DiagnosticLevel
    check: str  # e.g. "tool_contradiction"
    message: str
    refs: list[str] = Field(default_factory=list)  # ids of the policies, tasks, tools or limits

    def __str__(self) -> str:
        refs = ", ".join(r.encode("unicode_escape").decode() for r in self.refs)
        return f"[{self.level}] {self.check}: {self.message}" + (f" ({refs})" if refs else "")


class ContractDiagnostics(BaseModel):
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def fatal(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.level is DiagnosticLevel.FATAL]

    @property
    def has_fatal(self) -> bool:
        return bool(self.fatal)


def check_contract(contract: AgentContract) -> ContractDiagnostics:
    """Every problem in ``contract``, by check, then in the order the contract lists things."""
    return ContractDiagnostics(diagnostics=[d for check in _CHECKS for d in check(contract)])


Found = Iterator[Diagnostic]
_FATAL, _WARNING, _INFO = DiagnosticLevel.FATAL, DiagnosticLevel.WARNING, DiagnosticLevel.INFO


def _say(level: DiagnosticLevel, check: str, message: str, *refs: str) -> Diagnostic:
    return Diagnostic(level=level, check=check, message=message, refs=list(refs))


def _duplicate_ids(contract: AgentContract) -> Found:
    kinds = {
        "policies": [p.id for p in contract.policies],
        "tasks": [t.id for t in contract.tasks],
        "tools": [t.name for t in contract.tools],
    }
    for kind, ids in kinds.items():
        for name, count in Counter(ids).items():
            if count > 1:
                yield _say(_FATAL, "duplicate_id", f"{count} {kind} share the id {name!r}", name)


def _invalid_patterns(contract: AgentContract) -> Found:
    rules = [p for p in contract.policies if p.check is PolicyCheck.RULE]
    owned = [(p.pattern, f"policy {p.id!r}", p.id) for p in rules]
    owned += [(t.output_pattern, f"output_pattern of task {t.id!r}", t.id) for t in contract.tasks]
    numbered = enumerate(contract.constraints.forbidden_patterns, start=1)
    owned += [(p, f"forbidden pattern {n}", "forbidden_patterns") for n, p in numbered]
    for pattern, owner, ref in owned:
        try:
            re.compile(pattern or "")
        except (re.error, OverflowError) as exc:
            message = f"{owner} is not a valid regular expression: {exc}"
            yield _say(_FATAL, "invalid_pattern", message, ref)


def _invalid_schemas(contract: AgentContract) -> Found:
    owned = [(t.output_schema, f"output_schema of task {t.id!r}", t.id) for t in contract.tasks]
    owned += [(t.parameters, f"parameters of tool {t.name!r}", t.name) for t in contract.tools]
    for schema, owner, ref in owned:
        try:
            validator_for(schema or {}, default=Draft202012Validator).check_schema(schema or {})
        except (SchemaError, TypeError, AttributeError, OverflowError) as exc:
            detail = exc.message if isinstance(exc, SchemaError) else str(exc)
            message = f"{owner} is not a valid JSON Schema: {detail}"
            yield _say(_FATAL, "invalid_schema", message, ref)


def _undeclared_tools(contract: AgentContract) -> Found:
    declared = {t.name for t in contract.tools}
    if not declared:
        return
    for name in contract.constraints.allowed_tools:
        if name not in declared:
            yield _say(_WARNING, "undeclared_tool", f"allowed tool {name!r} is not in tools", name)
    for task in contract.tasks:
        for name in task.required_tools:
            if name not in declared:
                message = f"task {task.id!r} requires tool {name!r}, which is not in tools"
                yield _say(_WARNING, "undeclared_tool", message, task.id, name)


def _tool_contradictions(contract: AgentContract) -> Found:
    allowed = contract.constraints.allowed_tools
    for task in contract.tasks:
        for name in task.required_tools:
            if allowed and name not in allowed:
                message = f"task {task.id!r} requires tool {name!r}, which allowed_tools leaves out"
                yield _say(_FATAL, "tool_contradiction", message, task.id, name)


def _tool_budgets(contract: AgentContract) -> Found:
    limit = contract.constraints.max_tool_calls
    for task in contract.tasks:
        if limit is not None and (needed := len(set(task.required_tools))) > limit:
            message = f"task {task.id!r} requires {needed} tools, over max_tool_calls of {limit}"
            yield _say(_FATAL, "tool_budget", message, task.id, "max_tool_calls")


def _invalid_limits(contract: AgentContract) -> Found:
    limits = contract.constraints
    if limits.max_latency_ms is not None and limits.max_latency_ms <= 0:
        yield _say(_FATAL, "invalid_limit", "max_latency_ms must be over 0", "max_latency_ms")
    cost = limits.max_cost_per_interaction_usd
    if cost is not None and not (math.isfinite(cost) and cost >= 0):
        message = "max_cost_per_interaction_usd must be a number of 0 or more"
        yield _say(_FATAL, "invalid_limit", message, "max_cost_per_interaction_usd")
    if limits.max_tool_calls is not None and limits.max_tool_calls < 0:
        yield _say(_FATAL, "invalid_limit", "max_tool_calls must be 0 or more", "max_tool_calls")


def _unchecked_tasks(contract: AgentContract) -> Found:
    rules = any(p.check is PolicyCheck.RULE and p.pattern for p in contract.policies)
    for task in contract.tasks:
        formatted = task.output_schema is not None or task.output_pattern is not None
        checked = formatted or task.required_tools or rules
        if task.oracle is OracleType.RULE and not checked:
            message = (
                f"task {task.id!r} is for rules to check, but it has no output_schema, "
                "output_pattern or required_tools, and no policy has a pattern"
            )
            yield _say(_FATAL, "unchecked_task", message, task.id)


def _rules_without_pattern(contract: AgentContract) -> Found:
    for p in contract.policies:
        if p.check is PolicyCheck.RULE and not p.pattern:
            message = f"policy {p.id!r} is a rule without a pattern, so nothing checks it"
            yield _say(_WARNING, "rule_without_pattern", message, p.id)


def _ignored_patterns(contract: AgentContract) -> Found:
    for p in contract.policies:
        if p.pattern and p.check is not PolicyCheck.RULE:
            message = f"policy {p.id!r} has a pattern, which only a rule uses"
            yield _say(_WARNING, "ignored_pattern", message, p.id)


def _not_scored_yet(contract: AgentContract) -> Found:
    unscored = (PolicyCheck.HUMAN, PolicyCheck.METRIC)
    named = [(f"task {t.id!r}", t.id) for t in contract.tasks if t.oracle is OracleType.HUMAN]
    named += [(f"policy {p.id!r}", p.id) for p in contract.policies if p.check in unscored]
    for what, ref in named:
        message = f"{what} is for a human or a metric to check, which this release does not do"
        yield _say(_WARNING, "not_scored_yet", message, ref)


def _no_success_criteria(contract: AgentContract) -> Found:
    for task in contract.tasks:
        if task.oracle in (OracleType.LLM, OracleType.HYBRID) and not task.success_criteria:
            message = f"task {task.id!r} has no success_criteria, so the judge uses its description"
            yield _say(_INFO, "no_success_criteria", message, task.id)


_CHECKS: tuple[Callable[[AgentContract], Found], ...] = (
    _duplicate_ids,
    _invalid_patterns,
    _invalid_schemas,
    _undeclared_tools,
    _tool_contradictions,
    _tool_budgets,
    _invalid_limits,
    _unchecked_tasks,
    _rules_without_pattern,
    _ignored_patterns,
    _not_scored_yet,
    _no_success_criteria,
)
