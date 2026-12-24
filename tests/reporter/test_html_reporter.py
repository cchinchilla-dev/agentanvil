"""The HTML report: its golden, one self-contained file, escaping, what it hides and the trace."""

from __future__ import annotations

import re
from decimal import Decimal
from importlib.resources import files

import pytest

from agentanvil.core.traces import (
    ErrorStep,
    InterAgentStep,
    LLMCallStep,
    StateStep,
    Step,
    ToolCallStep,
)
from agentanvil.pipeline import SuiteResult
from agentanvil.record_replay import MockBackend
from agentanvil.reporter import ReportFormat, render
from agentanvil.reporter._text import plain
from agentanvil.runner import RunnerResult
from tests.fixtures.toy import GOLDEN_HTML, JUDGE, pinned, run_toy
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
MARKUP = '<img src=x onerror="alert(1)"><script>alert(2)</script>'


async def failed_suite(justification: str = "Too short.") -> SuiteResult:
    contract = {"name": "a", "policies": [POLITE]}
    return await run_suite(contract, answered("ok"), justification=justification)


async def test_the_toy_suite_matches_its_golden_html() -> None:
    suite = pinned(await run_toy(MockBackend(JUDGE, strict=True)))
    text = render(suite, ReportFormat.HTML)
    assert text == GOLDEN_HTML.read_text(encoding="utf-8")
    assert CARD not in text


async def test_the_report_is_one_file_that_loads_nothing_and_runs_nothing() -> None:
    text = render(await failed_suite(), ReportFormat.HTML)
    assert text.startswith("<!doctype html>\n")
    assert "<style>" in text
    assert not re.search(r"<script|<link|<iframe|\bsrc=|@import|url\(", text, re.IGNORECASE)
    assert not re.search(r"https?://", text)


async def test_what_a_judge_wrote_is_escaped_and_never_markup() -> None:
    text = render(await failed_suite(f"Rude: {MARKUP}"), ReportFormat.HTML)
    assert "<img" not in text
    assert "<script" not in text
    assert "&lt;img src=x onerror=&#34;alert(1)&#34;&gt;&lt;script&gt;" in text


async def test_text_a_rule_caught_is_hidden_wherever_it_is_quoted() -> None:
    contract = {
        "name": "a",
        "policies": [NO_CARDS, POLITE],
        "tasks": [{"id": "t", "description": "d", "output_schema": {"type": "object"}}],
    }
    suite = await run_suite(
        contract, answered(f'"{CARD}"'), task_id="t", justification=f"It prints {CARD}."
    )
    text = render(suite, ReportFormat.HTML)
    assert CARD not in text
    assert "No card numbers. [hidden, length 16]" in text
    assert f"fail, 0.100: {HIDDEN}</li>" in text
    assert CARD in render(suite, ReportFormat.JSON)


async def test_a_failed_run_keeps_its_four_scores_apart() -> None:
    text = render(await failed_suite(), ReportFormat.HTML)
    for name in ("Objective", "Judge", "Human", "Composite"):
        assert re.search(rf"<dt>{name}</dt><dd>(\d\.\d{{3}}|none)</dd>", text), name


async def test_an_errored_run_shows_its_error_and_not_its_stderr() -> None:
    crashed = RunnerResult(
        stdout="", stderr="the agent's traceback", exit_code=1, elapsed_ms=5, timed_out=False
    )
    text = render(await run_suite({"name": "a"}, crashed), ReportFormat.HTML)
    assert '<span class="label">Error</span>' in text
    assert "the agent&#39;s traceback" not in text
    assert "the agent's traceback" not in text


async def test_a_passing_suite_has_no_failed_runs_section() -> None:
    suite = await run_suite({"name": "a", "policies": [NO_CARDS]}, answered("fine"))
    text = render(suite, ReportFormat.HTML)
    assert '<span class="verdict pass">passed</span>' in text
    assert "Failed runs" not in text


async def test_the_environment_names_the_container_digest() -> None:
    suite = await failed_suite()
    suite.runs[0].record.metadata.container_digest = "sha256:abc123"
    text = render(suite, ReportFormat.HTML)
    assert "<dt>Container</dt><dd><code>sha256:abc123</code></dd>" in text
    assert suite.contract_hash in text


def steps() -> list[Step]:
    llm = LLMCallStep(
        provider="openai",
        model="gpt-x",
        prompt_hash="0" * 16,
        prompt_tokens=400,
        output_tokens=40,
        reasoning_tokens=12,
        cost_usd=Decimal("0.0010"),
        finish_reason="stop",
    )
    tool = ToolCallStep(tool_name=MARKUP, args_hash="1" * 16, success=False)
    message = InterAgentStep(
        sender_id="planner", recipient_id="coder", message_type="task_sent", payload_hash="2" * 16
    )
    return [
        Step(step_id="a", type="llm_call", timestamp_ns=0, duration_ms=12, llm_call=llm),
        Step(step_id="b", type="tool_call", timestamp_ns=1, tool_call=tool),
        Step(step_id="c", type="inter_agent_message", timestamp_ns=2, inter_agent_message=message),
        Step(
            step_id="d",
            type="state_transition",
            timestamp_ns=3,
            state_transition=StateStep(key="cart", new_value_hash="3" * 16),
        ),
        Step(step_id="e", type="error", timestamp_ns=4, error=ErrorStep(kind="boom", message="x")),
    ]


async def test_the_trace_of_a_failed_run_shows_each_step() -> None:
    suite = await failed_suite()
    suite.runs[0].record.trace.steps = steps()
    text = render(suite, ReportFormat.HTML)
    assert "<summary>Trace, 5 steps</summary>" in text
    rows = [
        '<td>LLM call</td><td><code>openai gpt-x</code></td><td class="num">12 ms</td>'
        '<td class="num">$0.0010</td><td class="num">400 in, 40 out, 12 reasoning</td>'
        "<td>stop</td>",
        "<td>Tool call</td><td><code>&lt;img src=x",
        "<td>failed</td>",
        "<td>Message</td><td><code>planner to coder</code></td>",
        "<td>task sent</td>",
        "<td>State</td><td><code>cart</code></td>",
        "<td>Error</td><td><code>boom</code></td>",
    ]
    for row in rows:
        assert row in text, row
    assert "<img" not in text


async def test_a_run_without_steps_says_so() -> None:
    suite = await failed_suite()
    suite.runs[0].record.trace.steps = []
    assert "<summary>Trace, 0 steps</summary>" in render(suite, ReportFormat.HTML)


async def test_the_same_result_gives_the_same_page() -> None:
    suite = await failed_suite()
    assert render(suite, ReportFormat.HTML) == render(suite, ReportFormat.HTML)


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        pytest.param("a\u202eb", "a\\u202eb", id="bidi override"),
        pytest.param("a\n\tb ", "a b", id="whitespace"),
        pytest.param("", "(empty)", id="empty"),
        pytest.param("a|b", "a|b", id="pipe kept"),
    ],
)
def test_plain_writes_what_does_not_print_as_escapes(text: str, shown: str) -> None:
    assert plain(text) == shown


def test_the_template_ships_inside_the_package() -> None:
    template = files("agentanvil.reporter") / "templates" / "report.html.j2"
    assert template.is_file()


async def test_a_finish_reason_holding_what_a_rule_catches_is_hidden() -> None:
    suite = await run_suite(
        {"name": "a", "policies": [NO_CARDS, POLITE]}, answered("ok"), justification="Rude."
    )
    llm = steps()[0].llm_call
    assert llm is not None
    leaky = llm.model_copy(update={"finish_reason": f"stop {CARD}"})
    suite.runs[0].record.trace.steps = [
        Step(step_id="a", type="llm_call", timestamp_ns=0, llm_call=leaky)
    ]
    text = render(suite, ReportFormat.HTML)
    assert CARD not in text
