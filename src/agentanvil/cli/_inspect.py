"""Commands that look at a contract or an agent without running it: `generate` and `analyze`."""

from __future__ import annotations

from pathlib import Path

import typer


def generate(
    contract: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="Path to contract YAML."
    ),
    seed: int = typer.Option(42, help="Seed that picks the scenarios past the coverage."),
    max_per_category: int = typer.Option(
        10, min=1, help="Scenarios per category, past it only to cover."
    ),
    category: list[str] = typer.Option(
        [], "--category", help="happy_path, edge_case or policy_violation; all by default."
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", dir_okay=False, help="YAML file to write. By default, stdout."
    ),
) -> None:
    """Generate test scenarios from a contract, as YAML for run --scenarios."""
    import yaml

    from agentanvil.cli import _helpers

    with _helpers.exit_on_error():
        loaded = _helpers.load_contract(contract)
        scenarios = _helpers.generated(
            loaded, seed=seed, max_per_category=max_per_category, categories=category
        )
        data = [scenario.model_dump(mode="json") for scenario in scenarios]
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)
        if output is None:
            typer.echo(text, nl=False)
        else:
            output.write_text(text, encoding="utf-8")
            typer.echo(f"{len(scenarios)} scenarios in {output}", err=True)


def analyze(
    agent: Path = typer.Argument(
        ..., help="Agent to read: a directory, a Python file or a template."
    ),
) -> None:
    """Show what an agent's code declares, without running it: framework, prompts, tools."""
    from agentanvil.analyzer import analyze_agent
    from agentanvil.cli import _helpers

    with _helpers.exit_on_error():
        typer.echo(analyze_agent(agent).model_dump_json(indent=2))
