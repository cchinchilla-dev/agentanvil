"""Tests for the AgentAnvil Typer CLI."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from agentanvil import __version__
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
