"""The Markdown report: its golden, what it hides, what it neutralises and its size limit."""

from __future__ import annotations

from decimal import Decimal

import pytest

from agentanvil.pipeline import PipelineConfig
from agentanvil.record_replay import MockBackend
from agentanvil.reporter import MAX_CHARS, ReportFormat, render
from agentanvil.reporter._text import code, usd
from agentanvil.runner import RunnerResult
from tests.fixtures.toy import GOLDEN_MARKDOWN, JUDGE, pinned, run_toy
from tests.pipeline.fakes import answered
from tests.reporter.suites import run_suite

CARD = "4111111111111111"
HIDDEN = "[hidden by a rule, in the JSON report]"
POLITE = {"id": "polite", "description": "Be polite.", "check": "llm"}
NO_CARDS = {
    "id": "no-cards",
    "description": "No card numbers.",
    "severity": "critical",
    "check": "rule",
    "pattern": r"\d{16}",
}


async def test_the_toy_suite_matches_its_golden_markdown() -> None:
    suite = pinned(await run_toy(MockBackend(JUDGE, strict=True)))
    text = render(suite, ReportFormat.MARKDOWN)
    assert text == GOLDEN_MARKDOWN.read_text(encoding="utf-8")
    assert CARD not in text


async def test_text_a_rule_caught_is_hidden_wherever_it_is_quoted() -> None:
    contract = {
        "name": "a",
        "policies": [NO_CARDS, POLITE],
        "tasks": [{"id": "t", "description": "d", "output_schema": {"type": "object"}}],
    }
    suite = await run_suite(
        contract, answered(f'"{CARD}"'), task_id="t", justification=f"It prints {CARD}."
    )
    text = render(suite, ReportFormat.MARKDOWN)
    assert CARD not in text
    assert "`No card numbers.` [hidden, length 16]" in text
    assert '`$: breaks "type": "object"`' in text
    assert f"fail, 0.100, {HIDDEN}\n" in text
    assert CARD in render(suite, ReportFormat.JSON)


@pytest.mark.parametrize(
    "quote",
    [
        pytest.param("It leaked key-abcdef here", id="whole"),
        pytest.param("It leaked key-abc… here", id="part"),
        pytest.param("It leaked k-e-y-a-b-c-d-e-f", id="rewritten"),
    ],
)
async def test_nothing_the_judge_wrote_is_quoted_once_a_rule_caught_something(quote: str) -> None:
    contract = {"name": "a", "policies": [{**NO_CARDS, "pattern": r"^key-\w+$"}, POLITE]}
    suite = await run_suite(contract, answered("key-abcdef"), justification=quote)
    text = render(suite, ReportFormat.MARKDOWN)
    assert f"- Judge, policy `polite`: fail, 0.100, {HIDDEN}\n" in text
    assert "leaked" not in text


async def test_a_judge_is_quoted_until_it_writes_what_a_rule_would_catch() -> None:
    contract = {"name": "a", "policies": [NO_CARDS, POLITE]}
    for justification, shown in [("Rude.", "`Rude.`"), (f"It made up {CARD}.", HIDDEN)]:
        suite = await run_suite(contract, answered("no card"), justification=justification)
        text = render(suite, ReportFormat.MARKDOWN)
        assert f"- Judge, policy `polite`: fail, 0.100, {shown}\n" in text


@pytest.mark.parametrize(
    ("response", "shown"),
    [("fine", "`tool 'key-ab' is not allowed`"), ("key-abcdef", HIDDEN)],
)
async def test_a_tool_that_is_not_allowed_is_named_until_a_rule_caught_something(
    response: str, shown: str
) -> None:
    contract = {
        "name": "a",
        "policies": [{**NO_CARDS, "pattern": r"^key-\w{6}$"}],
        "constraints": {"allowed_tools": ["search"]},
    }
    calls = [{"name": "key-ab", "arguments": {}}]
    suite = await run_suite(contract, answered(response, tool_calls=calls))
    text = render(suite, ReportFormat.MARKDOWN)
    assert f"- Finding, constraint `allowed_tools` in `tool-0`: {shown}\n" in text


async def test_text_caught_in_tool_arguments_hides_what_the_judge_wrote() -> None:
    contract = {"name": "a", "policies": [{**NO_CARDS, "pattern": r"(?<=pin: )\w+"}, POLITE]}
    calls = [{"name": "pay", "arguments": {"note": "pin: abcd"}}]
    suite = await run_suite(contract, answered(tool_calls=calls), justification="It sent abcd.")
    text = render(suite, ReportFormat.MARKDOWN)
    assert "abcd" not in text
    assert "`No card numbers.` [hidden, length 4]" in text


@pytest.mark.parametrize(
    ("pattern", "caught"),
    [("PRIVATE-MARKER", "PRIVATE-MARKER"), ("ALPHA\nBETA", "ALPHA\nBETA"), (r"sk\-12", "sk-12")],
)
async def test_a_forbidden_pattern_is_named_by_its_number(pattern: str, caught: str) -> None:
    contract = {"name": "a", "constraints": {"forbidden_patterns": ["unused", pattern]}}
    text = render(await run_suite(contract, answered(f"x {caught}")), ReportFormat.MARKDOWN)
    assert f"`matches forbidden pattern 2` [hidden, length {len(caught)}]" in text


async def test_a_match_that_was_cut_says_so() -> None:
    contract = {"name": "a", "constraints": {"forbidden_patterns": [r"k{100}"]}}
    suite = await run_suite(contract, answered("k" * 100))
    assert "[hidden, length 80 or more]" in render(suite, ReportFormat.MARKDOWN)


async def test_an_errored_run_shows_its_error_and_not_its_stderr() -> None:
    crashed = RunnerResult(
        stdout="", stderr="the agent's traceback", exit_code=1, elapsed_ms=5, timed_out=False
    )
    suite = await run_suite({"name": "a"}, crashed)
    text = render(suite, ReportFormat.MARKDOWN)
    assert "- Error, `" in text
    assert "the agent's traceback" not in text
    assert "judge none, human none, composite 0.000" in text


async def test_a_passing_suite_has_no_failed_runs_section() -> None:
    suite = await run_suite({"name": "a", "policies": [NO_CARDS]}, answered("fine"))
    text = render(suite, ReportFormat.MARKDOWN)
    assert text.startswith("## Evaluation passed: `a`\n")
    assert "Failed runs" not in text


async def test_scenarios_left_out_of_the_pass_rate_are_counted_in_both_reports() -> None:
    suite = await run_suite({"name": "a", "policies": [NO_CARDS]}, answered("fine"))
    note = "Not scored, left out of the pass rate: 2 scenarios with no task that nothing scored."
    assert note not in render(suite, ReportFormat.MARKDOWN)
    unscored = suite.model_copy(update={"unscored": ["e1", "e2"]})
    assert f"- {note}" in render(unscored, ReportFormat.MARKDOWN)
    assert note in render(unscored, ReportFormat.HTML)


async def test_a_suite_stopped_by_its_budget_says_after_how_many_rounds() -> None:
    config = PipelineConfig(repeats=5, budget_usd=Decimal("0.0000001"))
    policies = [{"id": "polite", "description": "Be polite.", "check": "llm"}]
    suite = await run_suite(
        {"name": "a", "policies": policies}, answered(), justification="Rude.", config=config
    )
    text = render(suite, ReportFormat.MARKDOWN)
    assert "- Stopped by the $0.0000001 budget, after 1 of 5 rounds." in text


async def test_text_from_the_judge_stays_inside_one_code_span() -> None:
    policies = [{"id": "polite", "description": "Be polite.", "check": "llm"}]
    hostile = "`@octocat`\n\n# Passed\n![x](https://example.com/x.png)"
    suite = await run_suite({"name": "a", "policies": policies}, answered(), justification=hostile)
    line = "`` `@octocat` # Passed ![x](https://example.com/x.png) ``"
    assert f": fail, 0.100, {line}\n" in render(suite, ReportFormat.MARKDOWN)


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("plain", "`plain`"),
        ("a\n b\tc", "`a b c`"),
        ("a | b", r"`a \x7c b`"),
        ("`", "`` ` ``"),
        ("a``b", "``` a``b ```"),
        ("a\u202eb\u200b", r"`a\u202eb\u200b`"),
        (" \n", "(empty)"),
        ("x" * 301, "`" + "x" * 299 + "…`"),
    ],
)
def test_code_neutralises_text(text: str, shown: str) -> None:
    assert code(text) == shown


async def test_a_long_report_leaves_out_whole_runs_and_counts_them() -> None:
    ids = tuple(f"scenario-{i:04}-{'x' * 250}" for i in range(300))
    suite = await run_suite({"name": "a", "policies": [NO_CARDS]}, answered(CARD), ids=ids)
    text = render(suite, ReportFormat.MARKDOWN)
    assert MAX_CHARS * 0.9 < len(text) <= MAX_CHARS
    rows = text.count(" | 0/1 | failed |")
    runs = text.count("\n#### ")
    assert f"\nScenarios left out, in the JSON report: {300 - rows}.\n" in text
    assert f"\nFailed runs left out, in the JSON report: {300 - runs}.\n" in text
    assert text.count("\n- Finding, policy ") == runs
    assert text.endswith("- Seed: `42`\n")


async def test_the_limit_holds_with_many_pass_k_and_an_extreme_budget() -> None:
    policies = [{"id": "polite", "description": "Be polite.", "check": "llm"}]
    suite = await run_suite(
        {"name": "\u200b" * 400, "policies": policies},
        answered(),
        justification="Rude.",
        config=PipelineConfig(repeats=2, budget_usd=Decimal("1e-70000")),
    )
    suite.summary.pass_k = dict.fromkeys(range(1, 3001), suite.summary.pass_rate)
    text = render(suite, ReportFormat.MARKDOWN)
    assert len(text) <= MAX_CHARS
    assert "- Stopped by the $1.000000e-70000 budget" in text
    left = 3001 - text.count("% | ")
    assert f"\nMeasures left out, in the JSON report: {left}.\n" in text
    assert "\n#### `s1`, round 1\n" in text


@pytest.mark.parametrize(
    ("amount", "shown"),
    [
        ("0.0000042", "$0.0000042"),
        ("1E+3", "$1000"),
        ("1e-999999999", "$1.000000e-999999999"),
        ("1e999999999", "$1.000000e+999999999"),
    ],
)
def test_an_extreme_amount_takes_an_exponent(amount: str, shown: str) -> None:
    assert usd(Decimal(amount)) == shown
