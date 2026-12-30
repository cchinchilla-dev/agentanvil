"""The JSON report: complete, stable and readable by other tools."""

from __future__ import annotations

import json

import pytest

from agentanvil.pipeline import GOLDEN, SuiteResult, golden_text
from agentanvil.record_replay import MockBackend
from agentanvil.reporter import FORMAT_VERSION, ReportFormat, render
from tests.fixtures.toy import JUDGE, ROOT, run_toy
from tests.pipeline.fakes import answered
from tests.reporter.suites import run_suite

CHECKED = {"constraints": {"forbidden_patterns": [r"\d{16}"]}}  # so every run is scored


async def test_the_report_reads_back_as_the_same_result() -> None:
    suite = await run_toy(MockBackend(JUDGE, strict=True))
    text = render(suite, ReportFormat.JSON)
    assert SuiteResult.model_validate_json(text) == suite
    assert text == render(SuiteResult.model_validate_json(text), ReportFormat.JSON)


async def test_the_report_is_the_golden_plus_its_format_version() -> None:
    suite = await run_toy(MockBackend(JUDGE, strict=True))
    report = json.loads(render(suite, ReportFormat.JSON))
    assert report.pop("format_version") == FORMAT_VERSION
    assert golden_text(report) == (ROOT / GOLDEN).read_text(encoding="utf-8")


async def test_keys_are_sorted_and_text_stays_readable() -> None:
    suite = await run_suite({"name": "atención", **CHECKED}, answered("está en camino 🚚"))
    text = render(suite, ReportFormat.JSON)
    assert text == json.dumps(json.loads(text), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert "atención" in text
    assert "está en camino 🚚" in text


async def test_a_lone_surrogate_does_not_break_the_report() -> None:
    suite = await run_suite({"name": "a", **CHECKED}, answered())
    suite.runs[0].record.contract.name = "a\ud800b"
    text = render(suite, ReportFormat.JSON)
    assert SuiteResult.model_validate_json(text).runs[0].record.contract.name == "a\ufffdb"


@pytest.mark.parametrize("fmt", [ReportFormat.SARIF])
async def test_a_format_without_a_renderer_says_so(fmt: ReportFormat) -> None:
    suite = await run_suite({"name": "a", **CHECKED}, answered())
    with pytest.raises(NotImplementedError, match=fmt.value):
        render(suite, fmt)
