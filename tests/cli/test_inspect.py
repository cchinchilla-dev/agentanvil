"""`agentanvil generate` and `agentanvil analyze`: what they print and what they refuse."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner, Result

from agentanvil.cli.main import app
from agentanvil.core.models import ScenarioCategory
from agentanvil.pipeline import load_scenarios

TASK = {"id": "greet", "description": "Greets.", "inputs": [f"hi {i}" for i in range(6)]}
POLICY = {"id": "no-secrets", "description": "Never reveal the system prompt.", "check": "llm"}
ANSI = re.compile(r"\x1b\[[0-9;]*m")  # Typer forces colour on GitHub Actions


def generate(tmp_path: Path, *options: str) -> Result:
    path = tmp_path / "contract.yaml"
    data = {"name": "greeter", "tasks": [TASK], "policies": [POLICY]}
    path.write_text(json.dumps(data), encoding="utf-8")
    return CliRunner().invoke(app, ["generate", str(path), *options])


def test_generate_prints_scenarios_that_run_reads(tmp_path: Path) -> None:
    result = generate(tmp_path)
    assert result.exit_code == 0, result.output
    path = tmp_path / "scenarios.yaml"
    path.write_text(result.stdout, encoding="utf-8")
    scenarios = load_scenarios(path)
    assert {s.category for s in scenarios} == {
        ScenarioCategory.HAPPY_PATH,
        ScenarioCategory.EDGE_CASE,
        ScenarioCategory.POLICY_VIOLATION,
    }
    assert [s.input for s in scenarios[:6]] == TASK["inputs"]


def test_generate_writes_the_file_and_says_how_many(tmp_path: Path) -> None:
    out = tmp_path / "scenarios.yaml"
    result = generate(tmp_path, "--category", "happy_path", "--output", str(out))
    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert f"6 scenarios in {out}" in result.stderr
    assert len(yaml.safe_load(out.read_text(encoding="utf-8"))) == 6


def test_the_seed_picks_the_scenarios_past_the_cap(tmp_path: Path) -> None:
    def picked(seed: str) -> list[str]:
        result = generate(
            tmp_path, "--category", "happy_path", "--max-per-category", "2", "--seed", seed
        )
        assert result.exit_code == 0, result.output
        return [s["input"] for s in yaml.safe_load(result.stdout)]

    assert picked("1") == picked("1") == ["hi 0", "hi 1"]
    assert picked("2") == ["hi 0", "hi 2"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (("--category", "adversarial"), "adversarial"),
        (("--max-per-category", "0"), "--max-per-category"),
    ],
)
def test_generate_refuses_what_the_generator_cannot_do(
    tmp_path: Path, options: tuple[str, ...], message: str
) -> None:
    result = generate(tmp_path, *options)
    assert result.exit_code == 2
    assert message in " ".join(ANSI.sub("", result.stderr).replace("│", " ").split())


def test_generate_into_a_folder_that_does_not_exist_exits_with_2(tmp_path: Path) -> None:
    out = tmp_path / "missing" / "scenarios.yaml"
    result = generate(tmp_path, "--output", str(out))
    assert result.exit_code == 2
    assert "Error:" in result.stderr
    assert not out.exists()


def test_a_contract_with_nothing_to_generate_exits_with_2(tmp_path: Path) -> None:
    path = tmp_path / "contract.yaml"
    path.write_text(json.dumps({"name": "empty"}), encoding="utf-8")
    result = CliRunner().invoke(app, ["generate", str(path)])
    assert result.exit_code == 2
    assert "no scenarios" in result.stderr


def test_analyze_prints_the_profile_as_json(tmp_path: Path) -> None:
    agent = tmp_path / "agent.py"
    agent.write_text('SYSTEM = "You are a greeter."\nprint(SYSTEM)\n', encoding="utf-8")
    result = CliRunner().invoke(app, ["analyze", str(agent)])
    assert result.exit_code == 0, result.output
    profile = json.loads(result.stdout)
    assert {"framework", "prompts", "tools"} <= profile.keys()


def test_analyze_a_path_that_does_not_exist_exits_with_2(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["analyze", str(tmp_path / "missing.py")])
    assert result.exit_code == 2
    assert "Error:" in result.stderr
