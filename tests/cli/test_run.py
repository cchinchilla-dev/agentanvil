"""`agentanvil run`: its reports, exit codes and what it refuses before any run."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import anyio
import pytest
from typer.testing import CliRunner, Result

from agentanvil.backends import pricing
from agentanvil.backends.direct import DirectBackend
from agentanvil.backends.retry import RetryPolicy
from agentanvil.cli import _helpers
from agentanvil.cli.main import app
from agentanvil.pipeline import SuiteResult
from agentanvil.record_replay import MockBackend
from tests.fixtures import toy
from tests.pipeline.test_run import without_verdicts

AGENT = """
import json, sys
given = json.load(sys.stdin)
print(json.dumps({"response": given["inputs"]["input"] + "!"}))
"""
TASK = {"id": "greet", "description": "Greets.", "oracle": "rule", "inputs": ["hi", "hello"]}
POLITE = {"id": "polite", "description": "Be polite.", "check": "llm"}
ANSI = re.compile(r"\x1b\[[0-9;]*m")  # Typer forces colour on GitHub Actions


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*_helpers.API_KEYS.values(), "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def run(tmp_path: Path, *options: str, pattern: str = "h.*!", **contract: Any) -> Result:
    """`run` on an agent that repeats its input, with one task checked by ``pattern``."""
    agent, path = tmp_path / "agent.py", tmp_path / "contract.yaml"
    agent.write_text(AGENT, encoding="utf-8")
    data = {"name": "greeter", "tasks": [{**TASK, "output_pattern": pattern}], **contract}
    path.write_text(json.dumps(data), encoding="utf-8")  # JSON is YAML
    out = ("--out-dir", str(tmp_path / "out"))
    return CliRunner().invoke(app, ["run", str(agent), "-c", str(path), *out, *options])


def read(tmp_path: Path) -> SuiteResult:
    text = (tmp_path / "out" / "report.json").read_text(encoding="utf-8")
    return SuiteResult.model_validate_json(text)


def test_run_writes_its_reports_and_exits_with_0_when_it_passes(tmp_path: Path) -> None:
    result = run(tmp_path, "--repeats", "3", "--seed", "7")
    assert result.exit_code == 0, result.output
    assert "greeter passed: pass rate 100.0%, threshold 85.0%" in result.stdout
    assert "18 runs, cost $0.0000 without the agent's LLM calls" in result.stdout
    assert "judge" not in result.stdout
    suite = read(tmp_path)
    assert (suite.config.seed, suite.config.repeats, suite.config.ks) == (7, 3, (1, 3))
    markdown = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert markdown.startswith("## Evaluation passed: `greeter`")
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert "<title>Evaluation passed: greeter</title>" in html


def test_run_exits_with_1_when_the_agent_does_not_pass(tmp_path: Path) -> None:
    result = run(tmp_path, pattern="hi!")
    assert result.exit_code == 1
    assert "greeter failed: pass rate 50.0%" in result.stdout
    assert not read(tmp_path).passed


def test_cli_run_respects_seed_for_scenario_generation(tmp_path: Path) -> None:
    task = {**TASK, "output_pattern": ".*", "inputs": [f"hi {i}" for i in range(6)]}

    def inputs(seed: str) -> list[str]:
        out = ("--seed", seed, "--max-per-category", "2")
        assert run(tmp_path, *out, tasks=[task]).exit_code == 0
        return [o.record.scenario.input for o in read(tmp_path).runs]

    assert inputs("1") == inputs("1")
    assert inputs("1") != inputs("2")


def test_scenarios_and_a_generator_cap_are_refused_together(tmp_path: Path) -> None:
    given = tmp_path / "scenarios.yaml"
    given.write_text("- {id: a, input: hi, expected_behavior: x}\n", encoding="utf-8")
    result = run(tmp_path, "--scenarios", str(given), "--max-per-category", "3")
    assert result.exit_code == 2
    assert "not both" in " ".join(ANSI.sub("", result.stderr).replace("│", " ").split())


def test_run_reads_the_scenarios_and_judges_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setattr(_helpers, "check_price", lambda model: None)
    monkeypatch.setattr(
        "agentanvil.backends.direct.DirectBackend",
        lambda provider, key: MockBackend(toy.JUDGE, strict=True),
    )
    args = ["run", str(toy.AGENT), "-c", str(toy.ROOT / "contract.yaml")]
    args += [
        "--scenarios",
        str(toy.ROOT / "scenarios.yaml"),
        "--judge",
        f"openai:{toy.JUDGE_MODEL}",
    ]
    args += ["--repeats", "2", "--out-dir", str(tmp_path / "out")]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1, result.output
    assert "without a judge" not in result.stdout
    markdown = toy.GOLDEN_MARKDOWN.read_text(encoding="utf-8")
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert text.split("### Environment")[0] == markdown.split("### Environment")[0]


def test_no_judge_says_what_was_not_checked(tmp_path: Path) -> None:
    result = run(tmp_path, "--no-judge", policies=[POLITE])
    assert result.exit_code == 0
    assert "without a judge: its policies and tasks were not checked" in result.stdout


def test_the_summary_says_why_the_judge_left_scenarios_unscored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = anyio.run(without_verdicts)
    _helpers.finish(suite, tmp_path, judged=True, agent_cost=True)
    out = capsys.readouterr().out
    assert "1 scenarios with no task that nothing scored, out of the pass rate" in out
    assert "in their runs, the judge gave no verdict in 1 calls, the first: no verdict" in out


def test_a_suite_with_nothing_scored_exits_with_2(tmp_path: Path) -> None:
    given = tmp_path / "scenarios.yaml"
    given.write_text(
        "- {id: a, input: hi, expected_behavior: x, category: edge_case}\n", encoding="utf-8"
    )
    result = run(tmp_path, "--scenarios", str(given))
    assert result.exit_code == 2
    assert "No scenario was scored" in result.stderr
    assert not (tmp_path / "out" / "report.json").exists()


def test_unscored_scenarios_are_counted_apart(tmp_path: Path) -> None:
    given = tmp_path / "scenarios.yaml"
    lines = [
        "- {id: t, input: hi, expected_behavior: x, task_id: greet, category: happy_path}",
        "- {id: a, input: hi, expected_behavior: x, category: edge_case}",
    ]
    given.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = run(tmp_path, "--scenarios", str(given))
    assert result.exit_code == 0, result.output
    assert "1 scenarios with no task that nothing scored, out of the pass rate" in result.stdout
    assert read(tmp_path).unscored == ["a"]


@pytest.mark.parametrize(
    ("options", "contract", "message"),
    [
        ((), {"policies": [POLITE]}, "pass --judge"),
        ((), {"tasks": [{**TASK, "oracle": "hybrid"}]}, "pass --judge"),
        (("--judge", "openai:gpt-4.1-mini", "--no-judge"), {}, "not both"),
        (("--judge", "gpt-4.1-mini"), {}, "is not PROVIDER:MODEL"),
        (("--judge", "acme:gpt-4.1-mini"), {}, "is not PROVIDER:MODEL"),
        (("--judge", "openai:gpt-4.1-mini"), {}, "needs OPENAI_API_KEY"),
        (("--judge", "openai:no-such-model"), {}, "has no price"),
        (("--judge", "anthropic:claude-haiku-4-5", "--record", "rec"), {}, "needs an openai judge"),
        (("--budget", "0"), {}, "budget_usd"),
        (("--budget", "nan"), {}, "budget_usd"),
        (("--threshold", "nan"), {}, "threshold"),
        ((), {"tasks": []}, "no scenarios"),
        ((), {"policies": [{"id": "x"}]}, "Invalid contract"),
        ((), {"constraints": {"forbidden_patterns": ["("]}}, "has 1 fatal problems"),
    ],
)
def test_run_refuses_what_it_cannot_evaluate(
    tmp_path: Path, options: tuple[str, ...], contract: dict[str, Any], message: str
) -> None:
    result = run(tmp_path, *options, **contract)
    assert result.exit_code == 2
    assert message in " ".join(ANSI.sub("", result.stderr).replace("│", " ").split())
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("entry", ["{}", "{input: 0.1}", "{input: free, output: 0.1}"])
def test_an_unusable_price_is_refused_before_any_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    table = tmp_path / "pricing.yaml"
    table.write_text(f"my-model: {entry}", encoding="utf-8")
    monkeypatch.setenv("AGENTANVIL_PRICING_FILE", str(table))
    monkeypatch.setattr(pricing, "_TABLE", None)
    result = run(tmp_path, "--judge", "openai:my-model")
    assert result.exit_code == 2
    assert "needs a number for both input and output" in result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("upstream", "warns"),
    [
        ("http://models.test/v1", True),
        ("https://models.test/v1", False),
        ("http://localhost:8000/v1", False),
        ("http://[::1]:8000/v1", False),
        ("http://[::1", False),
    ],
)
def test_a_cleartext_upstream_on_another_machine_warns(
    capsys: pytest.CaptureFixture[str], upstream: str, warns: bool
) -> None:
    _helpers.warn_cleartext(upstream)
    assert ("plain http" in capsys.readouterr().err) is warns


def test_a_contract_warning_is_printed_and_the_run_goes_on(tmp_path: Path) -> None:
    rule = {"id": "quiet", "description": "Stay quiet.", "check": "rule"}
    result = run(tmp_path, policies=[rule])
    assert result.exit_code == 0
    assert "[warning] rule_without_pattern: policy 'quiet'" in result.stderr
    assert (tmp_path / "out" / "report.json").exists()


def test_a_directory_without_a_main_module_is_refused(tmp_path: Path) -> None:
    contract = tmp_path / "contract.yaml"
    contract.write_text("name: a", encoding="utf-8")
    result = CliRunner().invoke(app, ["run", str(tmp_path), "-c", str(contract)])
    assert result.exit_code == 2
    assert "__main__.py" in result.stderr


def test_a_failing_judge_exits_with_2_and_does_not_print_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "PRIVATE-MARKER")

    once = RetryPolicy(max_attempts=1)

    def offline(provider: Any, key: str) -> DirectBackend:
        return DirectBackend(provider, key, base_url="http://127.0.0.1:9/v1", retry=once)

    monkeypatch.setattr("agentanvil.backends.direct.DirectBackend", offline)
    result = run(tmp_path, "--judge", "openai:gpt-4.1-mini", policies=[POLITE])
    assert result.exit_code == 2
    assert "Error: openai could not be reached" in result.stderr
    assert "PRIVATE-MARKER" not in result.output
