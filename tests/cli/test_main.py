"""Tests for the AgentAnvil Typer CLI."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentanvil import __version__
from agentanvil.backends import pricing
from agentanvil.cli.main import app

runner = CliRunner()


def test_cli_version_reports_installed_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "agentanvil" in result.stdout
    assert __version__ in result.stdout


def test_cli_validate_accepts_valid_contract(tmp_path: Path) -> None:
    yaml_path = tmp_path / "contract.yaml"
    yaml_path.write_text(
        """
name: test-agent
version: "1.0"
policies:
  - id: no_pii
    description: Never reveal PII
    severity: critical
    check: llm
tasks:
  - id: greet
    description: Greet user
    oracle: hybrid
constraints:
  max_latency_ms: 3000
"""
    )
    result = runner.invoke(app, ["validate", str(yaml_path)])
    assert result.exit_code == 0
    assert "test-agent" in result.stdout
    assert "valid" in result.stdout.lower()
    assert "1 policies" in result.stdout
    assert "1 tasks" in result.stdout


def test_cli_validate_rejects_unparseable_file(tmp_path: Path) -> None:
    yaml_path = tmp_path / "broken.yaml"
    yaml_path.write_text(": : not valid yaml [unclosed")
    result = runner.invoke(app, ["validate", str(yaml_path)])
    assert result.exit_code == 1
    assert "Invalid" in result.stdout or "✗" in result.stdout


def test_cli_validate_rejects_missing_required_field(tmp_path: Path) -> None:
    yaml_path = tmp_path / "no_name.yaml"
    yaml_path.write_text('version: "1.0"\n')
    result = runner.invoke(app, ["validate", str(yaml_path)])
    assert result.exit_code == 1


def test_cli_help_lists_the_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "version" in result.stdout
    assert "validate" in result.stdout
    assert "run" in result.stdout
    assert "replay" in result.stdout
    assert "generate" in result.stdout
    assert "analyze" in result.stdout


def test_cli_no_args_shows_help() -> None:
    result = runner.invoke(app, [])
    # Typer with `no_args_is_help=True` prints the help and exits with code 2
    # (Click convention for "missing required argument").
    assert result.exit_code == 2
    assert "Commands" in result.stdout or "Usage" in result.stdout


def test_cli_validate_lists_problems_and_fails_on_a_fatal_one(tmp_path: Path) -> None:
    yaml_path = tmp_path / "contract.yaml"
    yaml_path.write_text(
        """
name: test-agent
policies:
  - id: no_pii
    description: Never reveal PII
    check: rule
tasks:
  - id: refund
    description: Refund the order
    oracle: llm
    success_criteria: [Refunds it.]
    required_tools: [refund_order]
constraints:
  allowed_tools: [lookup_order]
"""
    )
    result = runner.invoke(app, ["validate", str(yaml_path)])
    assert result.exit_code == 1
    lines = result.stdout.splitlines()
    assert lines[0].startswith("[fatal] tool_contradiction: task 'refund' requires tool")
    assert lines[1].startswith("[warning] rule_without_pattern: policy 'no_pii'")
    assert "1 fatal problems" in lines[2]


def test_cli_validate_passes_with_warnings_only(tmp_path: Path) -> None:
    yaml_path = tmp_path / "contract.yaml"
    yaml_path.write_text("name: test-agent\ntasks:\n  - {id: greet, description: Greet user}\n")
    result = runner.invoke(app, ["validate", str(yaml_path)])
    assert result.exit_code == 0
    assert "[info] no_success_criteria: task 'greet'" in result.stdout
    assert "is valid" in result.stdout


WORKFLOW = """
name: refunds
constraints:
  max_cost_per_interaction_usd: 0.002
workflow:
  start: plan
  end: [answer]
  nodes:
    - {id: plan, kind: llm, min_input_tokens: 1000}
    - {id: answer, kind: llm, min_input_tokens: 1500}
  edges: [[plan, answer]]
"""


@pytest.fixture
def priced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    table = tmp_path / "pricing.yaml"
    table.write_text("my-model: {input: 0.001, output: 0.002}", encoding="utf-8")
    monkeypatch.setenv("AGENTANVIL_PRICING_FILE", str(table))
    monkeypatch.setattr(pricing, "_TABLE", None)
    contract = tmp_path / "contract.yaml"
    contract.write_text(WORKFLOW, encoding="utf-8")
    return contract


def test_cli_validate_prices_the_workflow_with_model(priced: Path) -> None:
    result = runner.invoke(app, ["validate", str(priced), "--model", "openai:my-model"])
    assert result.exit_code == 1
    assert result.stdout.startswith(
        "[fatal] infeasible_limit: a run needs at least $0.0025, over max_cost_per_interaction_usd"
    )


def test_cli_validate_without_model_leaves_the_cost_cap_unchecked(priced: Path) -> None:
    result = runner.invoke(app, ["validate", str(priced)])
    assert result.exit_code == 0
    assert result.stdout.startswith("[info] cost_not_checked:")


@pytest.mark.parametrize(
    ("model", "message"), [("my-model", "is not PROVIDER:MODEL"), ("openai:nope", "has no price")]
)
def test_cli_validate_refuses_a_model_it_cannot_price(
    priced: Path, model: str, message: str
) -> None:
    result = runner.invoke(app, ["validate", str(priced), "--model", model])
    assert result.exit_code == 2
    assert message in " ".join(result.stderr.replace("│", " ").split())


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ("[]", "cannot read the pricing table"),
        ("my-model: {input: -0.001, output: 0.001}", "is below 0"),
    ],
)
def test_cli_validate_refuses_a_pricing_table_it_cannot_use(
    priced: Path, table: str, message: str
) -> None:
    Path(os.environ["AGENTANVIL_PRICING_FILE"]).write_text(table, encoding="utf-8")
    result = runner.invoke(app, ["validate", str(priced), "--model", "openai:my-model"])
    assert result.exit_code == 2
    assert message in result.stderr


def test_cli_validate_exits_with_2_when_a_step_cannot_be_priced(priced: Path) -> None:
    priced.write_text(
        WORKFLOW.replace("min_input_tokens: 1000", "min_input_tokens: " + "9" * 40),
        encoding="utf-8",
    )
    result = runner.invoke(app, ["validate", str(priced), "--model", "openai:my-model"])
    assert result.exit_code == 2
    assert result.stderr.startswith("Error: The price of 'my-model'")
