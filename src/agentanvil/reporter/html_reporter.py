"""The HTML report: one file with the figures, the scenarios and each failed run with its trace.

The page is built in Python as plain strings and laid out by a Jinja2 template
that escapes every value, so no text from an agent or a judge reaches the page
as markup. It holds no script and loads nothing.
"""

from __future__ import annotations

from collections.abc import Callable

from jinja2 import Environment, PackageLoader, StrictUndefined
from pydantic import BaseModel, ConfigDict

from agentanvil.core.traces import Step
from agentanvil.evaluator.judge_types import JudgeCall
from agentanvil.evaluator.repeated import Estimate
from agentanvil.evaluator.results import Finding
from agentanvil.pipeline.results import RunOutcome, SuiteResult
from agentanvil.reporter._text import (
    HIDDEN,
    agent_wrote,
    caught,
    checks,
    environment,
    hidden,
    hider,
    is_cut,
    notes,
    number,
    outcome,
    plain,
    scores,
    usd,
)

_BAR = 120  # width of an interval bar, in SVG units
_TEMPLATES = Environment(
    loader=PackageLoader("agentanvil.reporter", "templates"),
    autoescape=True,
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
)


class _View(BaseModel):
    model_config = ConfigDict(frozen=True)


class _Pair(_View):
    name: str
    value: str


class _Measure(_View):
    name: str
    value: str
    interval: str
    band_x: str
    band_width: str
    mark_x: str


class _Scenario(_View):
    scenario_id: str
    passed: str
    result: str


class _Line(_View):
    """One error, finding or judge verdict of a failed run."""

    label: str
    ref: str
    meta: str = ""
    text: str = ""
    note: str = ""


class _Step(_View):
    kind: str
    name: str
    duration: str
    cost: str
    tokens: str
    result: str


class _FailedRun(_View):
    scenario_id: str
    round: int
    scores: list[_Pair]
    lines: list[_Line]
    steps: list[_Step]


class _Page(_View):
    passed: bool
    contract: str
    version: str
    contract_hash: str
    confidence: str
    measures: list[_Measure]
    notes: list[str]
    scenarios: list[_Scenario]
    failed: list[_FailedRun]
    environment: list[_Pair]


def render(result: SuiteResult) -> str:
    """The whole report as one HTML document.

    It never shows an agent's response or its stderr, nor the text that a rule
    of the contract caught; the JSON report holds them.
    """
    return _TEMPLATES.get_template("report.html.j2").render(page=_page(result), hidden=HIDDEN)


def _page(result: SuiteResult) -> _Page:
    summary, contract = result.summary, result.runs[0].record.contract
    measures = [_measure("Pass rate", summary.pass_rate)]
    measures += [_measure(f"pass^{k}", summary.pass_k[k]) for k in sorted(summary.pass_k)]
    return _Page(
        passed=result.passed,
        contract=plain(contract.name),
        version=plain(contract.version),
        contract_hash=result.contract_hash,
        confidence=f"{summary.confidence:.0%}",
        measures=measures,
        notes=notes(result),
        scenarios=[
            _Scenario(
                scenario_id=plain(s.scenario_id),
                passed=f"{s.successes}/{s.runs}",
                result=outcome(s),
            )
            for s in summary.scenarios
        ],
        failed=[_failed_run(run) for run in result.runs if not run.passed],
        environment=[_Pair(name=k, value=plain(v)) for k, v in environment(result).items()],
    )


def _measure(name: str, estimate: Estimate) -> _Measure:
    return _Measure(
        name=name,
        value=f"{estimate.value:.1%}",
        interval=f"{estimate.low:.1%} to {estimate.high:.1%}",
        band_x=_at(estimate.low),
        band_width=_at(estimate.high - estimate.low),
        mark_x=_at(estimate.value),
    )


def _at(fraction: float) -> str:
    return f"{min(max(fraction, 0.0), 1.0) * _BAR:.2f}"


def _failed_run(run: RunOutcome) -> _FailedRun:
    """The four scores apart, never as one, every error, finding and verdict, and the trace."""
    record = run.record
    hides = hider(record.contract, caught=caught(run.objective))

    def shown(text: str) -> str:
        return HIDDEN if hides(text) else plain(text)

    lines = [
        _Line(label="Error", ref=plain(step.error.kind), text=shown(step.error.message))
        for step in record.trace.steps
        if step.error is not None
    ]
    lines += [
        _finding(name, f, shown) for name, found in checks(run.objective).items() for f in found
    ]
    lines += [_call(call, shown) for call in (run.judge.calls if run.judge is not None else [])]
    return _FailedRun(
        scenario_id=plain(record.scenario.id),
        round=run.repeat + 1,
        scores=[_Pair(name=k.capitalize(), value=v) for k, v in scores(record).items()],
        lines=lines,
        steps=[_step(step, shown) for step in record.trace.steps],
    )


def _finding(check: str, finding: Finding, shown: Callable[[str], str]) -> _Line:
    severity = f" ({finding.severity.value})" if finding.severity is not None else ""
    where = f" in {plain(finding.location)}" if finding.location is not None else ""
    message = shown(finding.message) if agent_wrote(check, finding) else plain(finding.message)
    note = ""
    if finding.matched is not None:
        note = hidden(len(finding.matched), at_least=is_cut(finding.matched))
    return _Line(
        label=f"Finding, {check}",
        ref=plain(finding.ref),
        meta=severity + where,
        text=message,
        note=note,
    )


def _call(call: JudgeCall, shown: Callable[[str], str]) -> _Line:
    label, ref = f"Judge, {call.kind}", plain(call.policy_or_task_id)
    if call.verdict is None:
        return _Line(label=label, ref=ref, meta=" no verdict", text=shown(call.error or "unknown"))
    scope = ", out of scope" if call.verdict.out_of_scope_triggered else ""
    meta = f" {call.verdict.verdict}, {number(call.verdict.score)}{scope}"
    return _Line(label=label, ref=ref, meta=meta, text=shown(call.verdict.justification))


def _step(step: Step, shown: Callable[[str], str]) -> _Step:
    """A row of the trace: what each step did, how long it took and what it cost."""
    kind: str = step.type
    name, cost, tokens, result = "", "—", "—", "—"
    if step.llm_call is not None:
        call = step.llm_call
        kind, name, cost = "LLM call", shown(f"{call.provider} {call.model}"), usd(call.cost_usd)
        tokens = f"{call.prompt_tokens} in, {call.output_tokens} out"
        if call.reasoning_tokens:
            tokens += f", {call.reasoning_tokens} reasoning"
        result = shown(call.finish_reason)
    elif step.tool_call is not None:
        tool = step.tool_call
        kind, name, result = "Tool call", shown(tool.tool_name), "ok" if tool.success else "failed"
    elif step.inter_agent_message is not None:
        message = step.inter_agent_message
        kind, result = "Message", message.message_type.replace("_", " ")
        name = shown(f"{message.sender_id} to {message.recipient_id}")
    elif step.state_transition is not None:
        kind, name = "State", shown(step.state_transition.key)
    elif step.error is not None:
        kind, name, result = "Error", plain(step.error.kind), shown(step.error.message)
    duration = "—" if step.duration_ms is None else f"{step.duration_ms} ms"
    return _Step(
        kind=kind, name=name or "—", duration=duration, cost=cost, tokens=tokens, result=result
    )
