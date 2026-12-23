"""The Markdown report: what a reviewer needs from a `SuiteResult`, sized for a GitHub comment."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from decimal import Decimal

from agentanvil.evaluator.judge_types import JudgeCall
from agentanvil.evaluator.repeated import Estimate, ScenarioRepeats
from agentanvil.evaluator.results import Finding
from agentanvil.pipeline.results import RunOutcome, SuiteResult
from agentanvil.reporter._text import code, hidden, is_cut, quoter

MAX_CHARS = 65_536  # GitHub's limit for a comment
_FEW_SCENARIOS = 30  # below this many, the bootstrap intervals are approximate
_NOTE_ROOM = 100  # for the line that counts what was left out
_MAX_AMOUNT = 32  # digits on each side of the point before an amount takes an exponent


def render(result: SuiteResult) -> str:
    """The verdict and its figures, one row per scenario, and the detail of each failed run.

    At most `MAX_CHARS` characters: whole rows and whole failed runs are left out
    and counted. It never shows an agent's response or its stderr, nor the text
    that a rule of the contract caught; the JSON report holds them.
    """
    metadata = _metadata(result)
    head = [_title(result), _figures(result), _notes(result)]
    room = MAX_CHARS - len("\n\n".join([*head, metadata]))
    head.append(_scenarios(result.summary.scenarios, room // 2))
    failed = [_failed_run(run) for run in result.runs if not run.passed]
    if failed:
        head.append("### Failed runs")
        room = MAX_CHARS - len("\n\n".join([*head, metadata])) - _NOTE_ROOM
        kept = _fit(failed, room, gap=2)
        head += kept
        if len(kept) < len(failed):
            head.append(f"Failed runs left out, in the JSON report: {len(failed) - len(kept)}.")
    return "\n\n".join([*head, metadata]) + "\n"


def _title(result: SuiteResult) -> str:
    contract = result.runs[0].record.contract
    verdict = "passed" if result.passed else "failed"
    return (
        f"## Evaluation {verdict}: {code(contract.name)}\n\n"
        f"Contract version {code(contract.version)}, {code(result.contract_hash)}."
    )


def _figures(result: SuiteResult) -> str:
    summary = result.summary
    rows = [("Pass rate", summary.pass_rate)]
    rows += [(f"pass^{k}", summary.pass_k[k]) for k in sorted(summary.pass_k)]
    head = f"| Measure | Value | {summary.confidence:.0%} interval |"
    lines = [f"| {name} | {_estimate(value)} |" for name, value in rows]
    return _table(head, lines, MAX_CHARS // 4, "Measures")


def _estimate(estimate: Estimate) -> str:
    return f"{estimate.value:.1%} | {estimate.low:.1%} to {estimate.high:.1%}"


def _notes(result: SuiteResult) -> str:
    scenarios, config = len(result.summary.scenarios), result.config
    rounds = result.runs[-1].repeat + 1
    lines = [
        f"- Passes from a pass rate of {config.threshold:.1%}.",
        f"- Scenarios: {scenarios}. Rounds: {rounds}. Runs: {len(result.runs)}.",
        f"- Cost: {_usd(result.cost_usd)}.",
    ]
    if result.stopped_by_budget and config.budget_usd is not None:
        budget = _usd(config.budget_usd)
        lines.append(
            f"- Stopped by the {budget} budget, after {rounds} of {config.repeats} rounds."
        )
    calls = [call for run in result.runs if run.judge is not None for call in run.judge.calls]
    if unpriced := sum(not call.priced for call in calls):
        lines.append(f"- Judge calls without a known price, counted as $0: {unpriced}.")
    if scenarios < _FEW_SCENARIOS:
        lines.append(f"- The intervals are approximate with under {_FEW_SCENARIOS} scenarios.")
    return "\n".join(lines)


def _scenarios(scenarios: Sequence[ScenarioRepeats], room: int) -> str:
    rows = [f"| {code(s.scenario_id)} | {s.successes}/{s.runs} | {_result(s)} |" for s in scenarios]
    return "### Scenarios\n\n" + _table("| Scenario | Passed | Result |", rows, room, "Scenarios")


def _table(head: str, rows: Sequence[str], room: int, what: str) -> str:
    """A table of three columns with the rows that fit, and how many of ``what`` do not."""
    kept = _fit(rows, room, gap=1)
    table = "\n".join([head, "|---|---|---|", *kept])
    left = len(rows) - len(kept)
    return f"{table}\n\n{what} left out, in the JSON report: {left}." if left else table


def _result(scenario: ScenarioRepeats) -> str:
    if scenario.flaky:
        return "flaky"
    return "passed" if scenario.successes else "failed"


def _failed_run(run: RunOutcome) -> str:
    """The four scores apart, never as one, then every finding, error and judge verdict."""
    record, objective = run.record, run.objective
    checks = {
        "tool usage": objective.tool_usage_correctness.findings,
        "format": objective.format_compliance.findings,
        "policy": objective.policy_violations_rule.findings,
        "constraint": objective.constraint_compliance.findings,
    }
    caught = any(f.matched is not None for found in checks.values() for f in found)
    quote = quoter(record.contract, caught=caught)
    score = record.score
    scores = {
        "objective": score.objective,
        "judge": score.llm_judge,
        "human": score.human,
        "composite": score.composite,
    }
    lines = [f"#### {code(record.scenario.id)}, round {run.repeat + 1}", ""]
    lines.append("- Scores: " + ", ".join(f"{k} {_score(v)}" for k, v in scores.items()) + ".")
    lines += [
        f"- Error, {code(step.error.kind)}: {quote(step.error.message)}"
        for step in record.trace.steps
        if step.error is not None
    ]
    lines += [_finding(name, f, quote) for name, found in checks.items() for f in found]
    lines += [_call(call, quote) for call in (run.judge.calls if run.judge is not None else [])]
    return "\n".join(lines)


def _finding(check: str, finding: Finding, quote: Callable[[str], str]) -> str:
    severity = f" ({finding.severity.value})" if finding.severity is not None else ""
    where = f" in {code(finding.location)}" if finding.location is not None else ""
    # the name of a tool that is not allowed is the agent's; any other message is the contract's
    show = quote if (check, finding.ref) == ("constraint", "allowed_tools") else code
    message = show(finding.message)
    line = f"- Finding, {check} {code(finding.ref)}{severity}{where}: {message}"
    if finding.matched is None:
        return line
    return f"{line} {hidden(len(finding.matched), at_least=is_cut(finding.matched))}"


def _call(call: JudgeCall, quote: Callable[[str], str]) -> str:
    what = f"- Judge, {call.kind} {code(call.policy_or_task_id)}"
    if call.verdict is None:
        return f"{what}: no verdict, {quote(call.error or 'unknown error')}"
    scope = ", out of scope" if call.verdict.out_of_scope_triggered else ""
    verdict = f"{call.verdict.verdict}, {_score(call.verdict.score)}{scope}"
    return f"{what}: {verdict}, {quote(call.verdict.justification)}"


def _metadata(result: SuiteResult) -> str:
    """Where the first run happened; every run of a suite shares all but the time."""
    metadata = result.runs[0].record.metadata
    fields = {
        "Started": metadata.timestamp_iso,
        "AgentAnvil": metadata.agentanvil_version,
        "Runner": metadata.runner,
        "Container": metadata.container_digest,
        "Judge backend": metadata.backend,
        "Python": metadata.python_version,
        "Platform": metadata.platform,
        "Seed": str(result.config.seed),
    }
    lines = [f"- {name}: {code(value)}" for name, value in fields.items() if value is not None]
    return "\n".join(["### Environment", "", *lines])


def _fit(blocks: Sequence[str], room: int, *, gap: int) -> list[str]:
    """The blocks that fit in ``room`` characters with ``gap`` between them, in order."""
    kept: list[str] = []
    for block in blocks:
        if (size := len(block) + gap) <= room:
            kept.append(block)
            room -= size
    return kept


def _score(value: float | None) -> str:
    return "none" if value is None else f"{value:.3f}"


def _usd(amount: Decimal) -> str:
    exponent = amount.as_tuple().exponent
    fits = isinstance(exponent, int) and exponent >= -_MAX_AMOUNT
    return f"${amount:f}" if fits and amount.adjusted() < _MAX_AMOUNT else f"${amount:.6e}"
