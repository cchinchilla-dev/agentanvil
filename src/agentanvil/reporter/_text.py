"""What the Markdown and HTML reports share: untrusted text, hidden or made safe, and figures."""

from __future__ import annotations

import re
from collections.abc import Callable
from decimal import Decimal

from agentanvil.core.contracts import AgentContract, PolicyCheck
from agentanvil.core.run_record import RunRecord
from agentanvil.evaluator.repeated import ScenarioRepeats
from agentanvil.evaluator.results import Finding, ObjectiveResult
from agentanvil.pipeline.results import SuiteResult, no_verdict

FEW_SCENARIOS = 30  # below this many, the bootstrap intervals are approximate
HIDDEN = "[hidden by a rule, in the JSON report]"
_MAX_TEXT = 300
_MAX_AMOUNT = 32  # digits on each side of the point before an amount takes an exponent


def code(text: str) -> str:
    """``text`` as inline code on one line, where GitHub activates no mention, link or image.

    Whitespace collapses, and a pipe, which would split a table cell, or a
    character that does not print is written as its escape.
    """
    flat = " ".join(text.split())
    if len(flat) > _MAX_TEXT:
        flat = flat[: _MAX_TEXT - 1] + "…"
    shown = "".join(c if c.isprintable() and c != "|" else _escape(c) for c in flat)
    if not shown:
        return "(empty)"
    fence = "`" * (max((len(run) for run in re.findall("`+", shown)), default=0) + 1)
    pad = " " if "`" in shown else ""
    return f"{fence}{pad}{shown}{pad}{fence}"


def plain(text: str) -> str:
    """``text`` on one line, with each character that does not print written as its escape."""
    flat = " ".join(text.split())
    return "".join(c if c.isprintable() else _escape(c) for c in flat) or "(empty)"


def hider(contract: AgentContract, *, caught: bool) -> Callable[[str], bool]:
    """A function that tells whether to hide a text an agent or a judge wrote in a run.

    Such a text can quote a card number or a key that a rule ``caught``, whole, in
    part or rewritten, and a report may end up in public. So it is hidden whole in a
    run where a rule caught something, and also where a rule would catch it.
    """
    rules = [p.pattern for p in contract.policies if p.check == PolicyCheck.RULE and p.pattern]
    regexes = [re.compile(p) for p in [*rules, *contract.constraints.forbidden_patterns]]
    return lambda text: caught or any(r.search(text) for r in regexes)


def quoter(contract: AgentContract, *, caught: bool) -> Callable[[str], str]:
    """A function that shows as code what an agent or a judge wrote, unless `hider` hides it."""
    hides = hider(contract, caught=caught)
    return lambda text: HIDDEN if hides(text) else code(text)


def hidden(length: int, *, at_least: bool = False) -> str:
    return f"[hidden, length {length}{' or more' if at_least else ''}]"


def is_cut(matched: str) -> bool:
    """Whether a finding holds only the start of the text its pattern matched."""
    return matched.endswith("…")


def checks(objective: ObjectiveResult) -> dict[str, list[Finding]]:
    """The findings of each objective check, by the name a report gives it."""
    return {
        "tool usage": objective.tool_usage_correctness.findings,
        "format": objective.format_compliance.findings,
        "policy": objective.policy_violations_rule.findings,
        "constraint": objective.constraint_compliance.findings,
    }


def caught(objective: ObjectiveResult) -> bool:
    """Whether a rule of the contract caught some text in the run."""
    return any(f.matched is not None for found in checks(objective).values() for f in found)


def agent_wrote(check: str, finding: Finding) -> bool:
    """Whether a finding's message holds the agent's text: the name of a tool it may not use."""
    return (check, finding.ref) == ("constraint", "allowed_tools")


def scores(record: RunRecord) -> dict[str, str]:
    """The four scores of a run, apart: a report never folds them into one."""
    score = record.score
    values = {
        "objective": score.objective,
        "judge": score.llm_judge,
        "human": score.human,
        "composite": score.composite,
    }
    return {name: number(value) for name, value in values.items()}


def notes(result: SuiteResult) -> list[str]:
    """What qualifies the figures: threshold, size, cost, budget, missing prices, unscored."""
    scenarios, config = len(result.summary.scenarios), result.config
    rounds = result.runs[-1].repeat + 1
    lines = [
        f"Passes from a pass rate of {config.threshold:.1%}.",
        f"Scenarios: {scenarios}. Rounds: {rounds}. Runs: {len(result.runs)}.",
        f"Cost: {usd(result.cost_usd)}.",
    ]
    if result.stopped_by_budget and config.budget_usd is not None:
        budget = usd(config.budget_usd)
        lines.append(f"Stopped by the {budget} budget, after {rounds} of {config.repeats} rounds.")
    calls = [call for run in result.runs if run.judge is not None for call in run.judge.calls]
    if unpriced := sum(not call.priced for call in calls):
        lines.append(f"Judge calls without a known price, counted as $0: {unpriced}.")
    if scenarios < FEW_SCENARIOS:
        lines.append(f"The intervals are approximate with under {FEW_SCENARIOS} scenarios.")
    if result.unscored:
        lines.append(unscored(result))
    return lines


def unscored(result: SuiteResult) -> str:
    """The line that says which scenarios the pass rate leaves out."""
    count = len(result.unscored)
    left_out = f"{count} scenarios with no task that nothing scored"
    line = f"Not scored, left out of the pass rate: {left_out}."
    if errors := result.judge_errors():
        line += f" In their runs, {no_verdict(errors)}."
    return line


def environment(result: SuiteResult) -> dict[str, str]:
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
    return {name: value for name, value in fields.items() if value is not None}


def outcome(scenario: ScenarioRepeats) -> str:
    if scenario.flaky:
        return "flaky"
    return "passed" if scenario.successes else "failed"


def number(value: float | None) -> str:
    return "none" if value is None else f"{value:.3f}"


def usd(amount: Decimal) -> str:
    exponent = amount.as_tuple().exponent
    fits = isinstance(exponent, int) and exponent >= -_MAX_AMOUNT
    return f"${amount:f}" if fits and amount.adjusted() < _MAX_AMOUNT else f"${amount:.6e}"


def _escape(char: str) -> str:
    return char.encode("ascii", "backslashreplace").decode("ascii") if char != "|" else r"\x7c"
