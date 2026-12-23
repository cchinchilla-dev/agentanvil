"""The Markdown report: its golden, what it hides, what it neutralises and its size limit."""

from __future__ import annotations

from decimal import Decimal

import pytest

from agentanvil.pipeline import PipelineConfig
from agentanvil.record_replay import MockBackend
from agentanvil.reporter import MAX_CHARS, ReportFormat, render
from agentanvil.reporter._text import code, hider
from agentanvil.runner import RunnerResult
from tests.fixtures.toy import GOLDEN_MARKDOWN, JUDGE, pinned, run_toy
from tests.pipeline.fakes import answered
from tests.reporter.suites import run_suite

CARD = "4111111111111111"
LONG_NOTE = "note: " + " ".join(f"word{i:02}" for i in range(20))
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
        "policies": [NO_CARDS, {"id": "polite", "description": "Be polite.", "check": "llm"}],
        "tasks": [{"id": "t", "description": "d", "output_schema": {"type": "object"}}],
    }
    suite = await run_suite(
        contract, answered(f'"{CARD}"'), task_id="t", justification=f"It prints {CARD}."
    )
    text = render(suite, ReportFormat.MARKDOWN)
    assert CARD not in text
    assert "`No card numbers.` [hidden, length 16]" in text
    assert '`$: breaks "type": "object"`' in text
    assert "`It prints [hidden, length 16].`" in text
    assert CARD in render(suite, ReportFormat.JSON)


@pytest.mark.parametrize(
    ("pattern", "response", "text", "shown"),
    [
        (r"^key-\w+$", "key-abc", "it leaked key-abc here", "it leaked [hidden, length 7] here"),
        (r"^k\w+$", "k" * 101, f"saw {'k' * 101} there", "saw [hidden, length 101] there"),
        (
            r"^note: .+$",
            LONG_NOTE,
            f"It says {LONG_NOTE} there",
            "It says [hidden, length 145] there",
        ),
        (r"^a\nb$", "a\nb", "saw a b", "saw [hidden, length 3]"),
        (r"\d+", "1234", "card 1234 and 56", "card [hidden, length 4] and [hidden, length 2]"),
        (r"\d*", "none", "none", "none"),
    ],
)
async def test_a_caught_text_is_hidden_once_and_whole(
    pattern: str, response: str, text: str, shown: str
) -> None:
    contract = {"name": "a", "policies": [{**NO_CARDS, "pattern": pattern}]}
    suite = await run_suite(contract, answered(response))
    assert hider(suite.runs[0].record)(text) == shown


async def test_a_text_caught_in_tool_arguments_is_hidden() -> None:
    contract = {"name": "a", "policies": [{**NO_CARDS, "pattern": r"(?<=pin: )\w+"}]}
    calls = [{"name": "pay", "arguments": {"note": "pin: abcd"}}]
    suite = await run_suite(contract, answered(tool_calls=calls))
    assert hider(suite.runs[0].record)("it sent abcd") == "it sent [hidden, length 4]"


async def test_a_message_that_quotes_its_pattern_hides_it() -> None:
    contract = {"name": "a", "constraints": {"forbidden_patterns": ["PRIVATE-MARKER"]}}
    suite = await run_suite(contract, answered("x PRIVATE-MARKER"))
    text = render(suite, ReportFormat.MARKDOWN)
    assert "PRIVATE-MARKER" not in text
    assert "`forbidden pattern '[hidden, length 14]'` [hidden, length 14]" in text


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
