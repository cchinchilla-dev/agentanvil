"""Whether one run of a contract's workflow meets its limits and a task's required tools together.

The run is unrolled into at most ``K`` steps and each clause is tracked, so an unsatisfiable
set names the clauses that clash. ``K`` is a simple path up to each required tool's first call
and on to an end: since no step takes less than nothing, any set of clauses some run meets is met
by a run that short, so the bound never takes the place of a clause such as ``max_steps``. All
the checks share one time budget.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from agentanvil.core.contracts import AgentContract, Task
from agentanvil.core.diagnostics import Diagnostic, DiagnosticLevel, say
from agentanvil.core.workflow import WorkflowNode

if TYPE_CHECKING:
    from agentanvil.core._workflow_checks import _Paths

Clause = tuple[str, Decimal, Callable[[WorkflowNode], Decimal]]  # limit name, limit, step weight
BUDGET_S = 10.0  # for all the checks of one contract together


def joint_checks(
    contract: AgentContract, paths: _Paths, limits: list[Clause]
) -> Iterator[Diagnostic]:
    """``joint_infeasible`` per distinct clash; nothing when no check has two clauses."""
    called = {paths.nodes[n].tool for n in paths.usable}
    asks: list[tuple[Task | None, list[str]]] = [(None, [])] if len(limits) >= 2 else []
    for owner in contract.tasks:
        tools = [t for t in dict.fromkeys(owner.required_tools) if t in called]
        if tools and len(limits) + len(tools) >= 2:
            asks.append((owner, tools))
    if not asks:
        return
    try:
        import z3
    except ImportError:
        message = "install agentanvil[analysis] to check the limits and required tools together"
        yield say(DiagnosticLevel.INFO, "joint_check_skipped", message)
        return
    seen: set[frozenset[str]] = set()
    deadline = time.monotonic() + BUDGET_S
    for task, tools in asks:
        left_ms = int((deadline - time.monotonic()) * 1000)
        outcome, core = (
            _solve(z3, paths, limits, tools, left_ms) if left_ms > 0 else ("unknown", [])
        )
        if outcome == "unknown":
            where = "the limits" if task is None else f"task {task.id!r}"
            message = (
                f"the solver could not tell in {BUDGET_S:g} s whether {where} can be met together"
            )
            yield say(DiagnosticLevel.WARNING, "joint_check_undecided", message)
        elif outcome == "unsat" and frozenset(core) not in seen:
            seen.add(frozenset(core))
            yield _clash(task, core)


def _clash(task: Task | None, core: list[str]) -> Diagnostic:
    limits = [c for c in core if not c.startswith("tool:")]
    tools = [c.removeprefix("tool:") for c in core if c.startswith("tool:")]
    parts = list(limits)
    if task is not None and tools:
        owned = " and ".join(repr(t) for t in tools)
        plural = "s" if len(tools) > 1 else ""
        parts.append(f"the required tool{plural} {owned} of task {task.id!r}")
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    refs = [*limits, *([task.id] if task is not None and tools else []), *tools]
    message = f"no run of the workflow meets {listed} together"
    return say(DiagnosticLevel.FATAL, "joint_infeasible", message, *refs)


def _solve(
    z3: Any, paths: _Paths, limits: list[Clause], tools: list[str], timeout_ms: int
) -> tuple[str, list[str]]:
    nodes = [n for n in paths.nodes if n in paths.usable]
    index = {n: i for i, n in enumerate(nodes)}
    k = len(nodes) * (len(tools) + 1)
    steps = [z3.Int(f"step_{i}") for i in range(k)]
    length = z3.Int("length")
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.set("core.minimize", True)
    solver.add(length >= 1, length <= k, steps[0] == index[paths.start])
    solver.add(*[z3.And(s >= 0, s < len(nodes)) for s in steps])
    moves = [(index[a], index[b]) for a in nodes for b in paths.next[a] if b in index]
    for i in range(k - 1):
        follows = [z3.And(steps[i] == a, steps[i + 1] == b) for a, b in moves]
        solver.add(z3.Implies(i + 1 < length, z3.Or(*follows) if follows else z3.BoolVal(False)))
    ends = [index[e] for e in paths.ends if e in index]
    last = [z3.And(length == i + 1, z3.Or(*[steps[i] == e for e in ends])) for i in range(k)]
    solver.add(z3.Or(*last))
    clauses: dict[str, Any] = {}
    for name, limit, weight in limits:
        amounts = [weight(paths.nodes[n]) for n in nodes]
        terms = [z3.If(i < length, _amount(z3, s, amounts), 0) for i, s in enumerate(steps)]
        clauses[name] = z3.Sum(*terms) <= z3.RealVal(str(limit))
    for name in tools:
        calls = [index[n] for n in nodes if paths.nodes[n].tool == name]
        hits = [z3.And(i < length, s == c) for i, s in enumerate(steps) for c in calls]
        clauses[f"tool:{name}"] = z3.Or(*hits)
    for name, clause in clauses.items():
        solver.assert_and_track(clause, z3.Bool(name))
    result = solver.check()
    if result == z3.unsat:
        named = {str(c) for c in solver.unsat_core()}
        return "unsat", [n for n in clauses if n in named]
    return ("unknown" if result == z3.unknown else "sat"), []


def _amount(z3: Any, step: Any, amounts: list[Decimal]) -> Any:
    value = z3.RealVal(0)
    for i, amount in enumerate(amounts):
        if amount != 0:
            value = z3.If(step == i, z3.RealVal(str(amount)), value)
    return value
