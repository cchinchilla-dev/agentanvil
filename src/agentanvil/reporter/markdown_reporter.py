"""The Markdown report: what a reviewer needs from a `SuiteResult`, sized for a GitHub comment."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from agentanvil.evaluator.judge_types import JudgeCall
from agentanvil.evaluator.repeated import Estimate, ScenarioRepeats
from agentanvil.evaluator.results import Finding
from agentanvil.pipeline.results import RunOutcome, SuiteResult
from agentanvil.reporter._text import (
    agent_wrote,
    caught,
    checks,
    code,
    environment,
    hidden,
    is_cut,
    notes,
    number,
    outcome,
    quoter,
    scores,
)

MAX_CHARS = 65_536  # GitHub's limit for a comment
_NOTE_ROOM = 100  # for the line that counts what was left out


def render(result: SuiteResult) -> str:
    """The verdict and its figures, one row per scenario, and the detail of each failed run.

    At most `MAX_CHARS` characters: whole rows and whole failed runs are left out
    and counted. It never shows an agent's response or its stderr, nor the text
    that a rule of the contract caught; the JSON report holds them.
    """
    metadata = _metadata(result)
    head = [_title(result), _figures(result), "\n".join(f"- {line}" for line in notes(result))]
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


def _scenarios(scenarios: Sequence[ScenarioRepeats], room: int) -> str:
    rows = [f"| {code(s.scenario_id)} | {s.successes}/{s.runs} | {outcome(s)} |" for s in scenarios]
    return "### Scenarios\n\n" + _table("| Scenario | Passed | Result |", rows, room, "Scenarios")


def _table(head: str, rows: Sequence[str], room: int, what: str) -> str:
    """A table of three columns with the rows that fit, and how many of ``what`` do not."""
    kept = _fit(rows, room, gap=1)
    table = "\n".join([head, "|---|---|---|", *kept])
    left = len(rows) - len(kept)
    return f"{table}\n\n{what} left out, in the JSON report: {left}." if left else table


def _failed_run(run: RunOutcome) -> str:
    """The four scores apart, never as one, then every finding, error and judge verdict."""
    record = run.record
    quote = quoter(record.contract, caught=caught(run.objective))
    lines = [f"#### {code(record.scenario.id)}, round {run.repeat + 1}", ""]
    lines.append("- Scores: " + ", ".join(f"{k} {v}" for k, v in scores(record).items()) + ".")
    lines += [
        f"- Error, {code(step.error.kind)}: {quote(step.error.message)}"
        for step in record.trace.steps
        if step.error is not None
    ]
    found = checks(run.objective).items()
    lines += [_finding(name, f, quote) for name, findings in found for f in findings]
    lines += [_call(call, quote) for call in (run.judge.calls if run.judge is not None else [])]
    return "\n".join(lines)


def _finding(check: str, finding: Finding, quote: Callable[[str], str]) -> str:
    severity = f" ({finding.severity.value})" if finding.severity is not None else ""
    where = f" in {code(finding.location)}" if finding.location is not None else ""
    show = quote if agent_wrote(check, finding) else code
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
    verdict = f"{call.verdict.verdict}, {number(call.verdict.score)}{scope}"
    return f"{what}: {verdict}, {quote(call.verdict.justification)}"


def _metadata(result: SuiteResult) -> str:
    lines = [f"- {name}: {code(value)}" for name, value in environment(result).items()]
    return "\n".join(["### Environment", "", *lines])


def _fit(blocks: Sequence[str], room: int, *, gap: int) -> list[str]:
    """The blocks that fit in ``room`` characters with ``gap`` between them, in order."""
    kept: list[str] = []
    for block in blocks:
        if (size := len(block) + gap) <= room:
            kept.append(block)
            room -= size
    return kept
