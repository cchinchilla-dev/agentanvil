"""Checks of a contract's workflow: its references, the steps it allows, the least each limit needs.

Each limit is checked on its own, against the cheapest way from ``start`` to an ``end`` for
that limit alone; whether one run can meet them all together is a joint check.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Callable, Iterator
from decimal import Decimal
from itertools import count

from agentanvil.core.contracts import AgentContract
from agentanvil.core.diagnostics import Diagnostic, DiagnosticLevel, say
from agentanvil.core.workflow import CostFunction, NodeKind, Workflow, WorkflowNode

_FATAL, _WARNING, _INFO = DiagnosticLevel.FATAL, DiagnosticLevel.WARNING, DiagnosticLevel.INFO
_NEAR = Decimal("0.9")  # share of a limit from which the least a run needs is a warning

Found = Iterator[Diagnostic]
Weight = Callable[[WorkflowNode], Decimal]


def workflow_checks(contract: AgentContract, cost_fn: CostFunction | None) -> Found:
    """The workflow's problems; nothing when the contract declares none."""
    flow = contract.workflow
    if flow is None:
        return
    broken = list(_references(flow))
    yield from broken
    if broken:
        return
    declared = {t.name for t in contract.tools}
    allowed = set(contract.constraints.allowed_tools)
    for node in flow.nodes:
        if node.tool is not None and declared and node.tool not in declared:
            message = f"step {node.id!r} calls tool {node.tool!r}, which is not in tools"
            yield say(_WARNING, "workflow_tool", message, node.id, node.tool)
        if node.tool is not None and allowed and node.tool not in allowed:
            message = f"step {node.id!r} calls tool {node.tool!r}, which allowed_tools leaves out"
            yield say(_WARNING, "forbidden_step", message, node.id, node.tool)
    paths = _Paths(flow, allowed)
    if not paths.usable:
        message = f"no end step can be reached from {flow.start!r} through the allowed steps"
        yield say(_FATAL, "unreachable_end", message, flow.start, *flow.end)
        return
    yield from _required_tools(contract, paths)
    yield from _limits(contract, flow, paths, cost_fn)


def _references(flow: Workflow) -> Found:
    ids = [n.id for n in flow.nodes]
    for name, times in Counter(ids).items():
        if times > 1:
            yield say(_FATAL, "workflow_reference", f"{times} steps share the id {name!r}", name)
    known = set(ids)
    named = [(flow.start, "start")] + [(e, "end") for e in flow.end]
    named += [(n, f"the edge {a!r} → {b!r}") for a, b in flow.edges for n in (a, b)]
    for name, where in named:
        if name not in known:
            message = f"{where} names step {name!r}, which the workflow does not have"
            yield say(_FATAL, "workflow_reference", message, name)
    for node in flow.nodes:
        if node.kind is NodeKind.TOOL and node.tool is None:
            yield say(_FATAL, "workflow_reference", f"tool step {node.id!r} names no tool", node.id)
        if node.kind is NodeKind.LLM and node.tool is not None:
            message = f"LLM step {node.id!r} names a tool, which only a tool step calls"
            yield say(_FATAL, "workflow_reference", message, node.id)


def _required_tools(contract: AgentContract, paths: _Paths) -> Found:
    reachable = {paths.nodes[i].tool for i in paths.usable}
    allowed = contract.constraints.allowed_tools
    for task in contract.tasks:
        for name in dict.fromkeys(task.required_tools):
            if name not in reachable and (not allowed or name in allowed):
                message = (
                    f"task {task.id!r} requires tool {name!r}, which no run of the workflow calls"
                )
                yield say(_FATAL, "required_tool_off_graph", message, task.id, name)


def _limits(
    contract: AgentContract, flow: Workflow, paths: _Paths, cost_fn: CostFunction | None
) -> Found:
    limits = contract.constraints
    checked: list[tuple[str, Decimal, Weight, str]] = []
    if limits.max_latency_ms is not None and limits.max_latency_ms > 0:
        latency: Weight = lambda n: Decimal(n.min_latency_ms)  # noqa: E731
        checked.append(("max_latency_ms", Decimal(limits.max_latency_ms), latency, "{} ms"))
    if limits.max_tool_calls is not None and limits.max_tool_calls >= 0:
        calls: Weight = lambda n: Decimal(n.kind is NodeKind.TOOL)  # noqa: E731
        checked.append(("max_tool_calls", Decimal(limits.max_tool_calls), calls, "{} tool call{}"))
    if flow.max_steps is not None:
        checked.append(("max_steps", Decimal(flow.max_steps), lambda n: Decimal(1), "{} step{}"))
    cost = limits.max_cost_per_interaction_usd
    if cost is not None and math.isfinite(cost) and cost >= 0:
        if cost_fn is not None:
            priced = _priced(cost_fn)
            checked.append(("max_cost_per_interaction_usd", Decimal(str(cost)), priced, "${}"))
        elif any(paths.nodes[i].kind is NodeKind.LLM for i in paths.usable):
            message = "the workflow's LLM steps have no price, so the cheapest run is not checked"
            yield say(_INFO, "cost_not_checked", message, "max_cost_per_interaction_usd")
    for name, limit, weight, unit in checked:
        least, path = paths.cheapest(weight)
        shown = unit.format(_plain(least), "" if least == 1 else "s")
        if least > limit:
            message = f"a run needs at least {shown}, over {name} of {_plain(limit)}"
            yield say(_FATAL, "infeasible_limit", message, name, *path)
        elif least > 0 and least >= _NEAR * limit:
            message = f"a run needs at least {shown}, close to {name} of {_plain(limit)}"
            yield say(_WARNING, "near_limit", message, name, *path)


def _priced(cost_fn: CostFunction) -> Weight:
    def weight(node: WorkflowNode) -> Decimal:
        if node.kind is not NodeKind.LLM:
            return Decimal(0)
        return cost_fn(node.min_input_tokens, node.min_output_tokens)

    return weight


def _plain(number: Decimal) -> str:
    return format(number.normalize(), "f")


class _Paths:
    """The allowed steps of a workflow and the moves between them."""

    def __init__(self, flow: Workflow, allowed: set[str]) -> None:
        self.start = flow.start
        self.nodes = {
            n.id: n for n in flow.nodes if n.tool is None or not allowed or n.tool in allowed
        }
        self.next: dict[str, list[str]] = {i: [] for i in self.nodes}
        back: dict[str, list[str]] = {i: [] for i in self.nodes}
        for a, b in flow.edges:
            if a in self.nodes and b in self.nodes:
                self.next[a].append(b)
                back[b].append(a)
        self.ends = [e for e in dict.fromkeys(flow.end) if e in self.nodes]
        forward = _reach([self.start] if self.start in self.nodes else [], self.next)
        self.usable = forward & _reach(self.ends, back)  # steps on some way from start to an end

    def cheapest(self, weight: Weight) -> tuple[Decimal, list[str]]:
        """The least total ``weight`` from ``start`` to an end, and the steps that give it."""
        least = {self.start: weight(self.nodes[self.start])}
        before: dict[str, str] = {}
        tick = count()
        queue = [(least[self.start], next(tick), self.start)]
        done: set[str] = set()
        while queue:
            total, _, step = heapq.heappop(queue)
            if step in done:
                continue
            done.add(step)
            for after in self.next[step]:
                candidate = total + weight(self.nodes[after])
                if after not in least or candidate < least[after]:
                    least[after], before[after] = candidate, step
                    heapq.heappush(queue, (candidate, next(tick), after))
        end = min((e for e in self.ends if e in least), key=lambda e: least[e])
        path = [end]
        while path[-1] in before:
            path.append(before[path[-1]])
        return least[end], path[::-1]


def _reach(starts: list[str], moves: dict[str, list[str]]) -> set[str]:
    seen, pending = set(starts), list(starts)
    while pending:
        for after in moves[pending.pop()]:
            if after not in seen:
                seen.add(after)
                pending.append(after)
    return seen
