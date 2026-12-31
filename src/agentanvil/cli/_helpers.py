"""What `run` and `replay` share: inputs, judge, evaluation, report files and exit codes."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from urllib.parse import urlsplit

import typer
import yaml
from pydantic import ValidationError

from agentanvil.backends.direct import DirectBackend, ProviderName
from agentanvil.backends.pricing import cost_for, has_price
from agentanvil.cli import _runner
from agentanvil.core.contract_checks import DiagnosticLevel, check_contract
from agentanvil.core.contracts import AgentContract, PolicyCheck
from agentanvil.core.models import OracleType, Scenario
from agentanvil.evaluator import SingleJudge
from agentanvil.exceptions import AgentAnvilError, BackendError, ContractValidationError
from agentanvil.generator import GeneratorConfig, generate
from agentanvil.pipeline import (
    PipelineConfig,
    ProxyBoundary,
    SuiteResult,
    check_scenarios,
    run_scenarios,
)
from agentanvil.pipeline.results import no_verdict
from agentanvil.reporter import ReportFormat, render
from agentanvil.runner import Runner

API_KEYS: dict[ProviderName, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GEMINI_API_KEY",
}


@contextlib.contextmanager
def exit_on_error() -> Iterator[None]:
    """Exit with 2 and the reason on stderr when an evaluation cannot be done."""
    try:
        yield
    except (AgentAnvilError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc


def load_contract(path: Path) -> AgentContract:
    """The contract at ``path``, its warnings on stderr; a fatal problem stops the evaluation."""
    try:
        contract = AgentContract.from_yaml(path)
    except (yaml.YAMLError, ValidationError, UnicodeDecodeError) as exc:
        raise ContractValidationError(f"Invalid contract {path}: {exc}") from exc
    found = check_contract(contract)
    for diagnostic in found.diagnostics:
        if diagnostic.level is not DiagnosticLevel.INFO:
            typer.echo(str(diagnostic), err=True)
    if found.has_fatal:
        raise ContractValidationError(f"Contract {path} has {len(found.fatal)} fatal problems")
    return contract


def generated(
    contract: AgentContract, *, seed: int, max_per_category: int, categories: Sequence[str] = ()
) -> list[Scenario]:
    """The generator's scenarios for ``contract``; `ContractValidationError` when there are none."""
    try:
        fields = {"seed": seed, "max_per_category": max_per_category}
        config = GeneratorConfig.model_validate(
            {**fields, "categories": list(categories)} if categories else fields
        )
    except ValidationError as exc:
        raise typer.BadParameter(exc.errors()[0]["msg"], param_hint="--category") from exc
    scenarios = generate(contract, config=config)
    return check_scenarios(scenarios, source=f"what contract {contract.name!r} generates")


def check_agent(path: Path) -> None:
    """Python runs a file, or a directory with a ``__main__.py``."""
    if path.is_dir() and not (path / "__main__.py").is_file():
        raise typer.BadParameter(f"{path} has no __main__.py", param_hint="AGENT")


def needs_judge(contract: AgentContract, scenarios: Sequence[Scenario]) -> bool:
    """Whether a policy, or the task of a scenario, is for an LLM judge to check."""
    if any(policy.check is PolicyCheck.LLM for policy in contract.policies):
        return True
    judged = {t.id for t in contract.tasks if t.oracle in (OracleType.LLM, OracleType.HYBRID)}
    return any(scenario.task_id in judged for scenario in scenarios)


def split_judge(spec: str, option: str = "--judge") -> tuple[ProviderName, str]:
    """The provider and the model of ``PROVIDER:MODEL``."""
    name, _, model = spec.partition(":")
    provider = next((known for known in API_KEYS if known == name), None)
    if provider is None or not model:
        expected = ", ".join(API_KEYS)
        raise typer.BadParameter(
            f"{spec!r} is not PROVIDER:MODEL with one of {expected}", param_hint=option
        )
    return provider, model


def api_key(provider: ProviderName) -> str:
    key = os.environ.get(API_KEYS[provider], "")
    if not key:
        raise BackendError(f"the {provider} judge needs {API_KEYS[provider]} in the environment")
    return key


_PROBES = ((1, 1), (1000, 0), (0, 1000))  # tokens priced to check a table entry


def check_price(model: str, role: str = "judge") -> None:
    """Refuse a model without a usable price before a call is paid: its cost would be unknown."""
    try:
        priced = has_price(model)
    except ValueError as exc:
        raise BackendError(f"cannot read the pricing table: {exc}") from exc
    if not priced:
        raise BackendError(
            f"the {role} model {model!r} has no price: add it to a pricing file and set"
            " AGENTANVIL_PRICING_FILE to its path"
        )
    try:
        rates = [cost_for("", model, input_tokens=i, output_tokens=o) for i, o in _PROBES]
    except (KeyError, ArithmeticError) as exc:
        raise BackendError(
            f"the price of the {role} model {model!r} needs a number for both input and output"
        ) from exc
    if any(rate < 0 for rate in rates):
        raise BackendError(f"the price of the {role} model {model!r} is below 0")


def warn_cleartext(upstream: str) -> None:
    """Warn when the agent's LLM calls would leave this machine unencrypted."""
    try:
        parts = urlsplit(upstream)
    except ValueError:  # the boundary refuses it, with the reason
        return
    if parts.scheme == "http" and parts.hostname not in ("127.0.0.1", "localhost", "::1"):
        typer.echo(
            f"Warning: {parts.hostname} is reached over plain http: the agent's prompts and API"
            " key travel unencrypted",
            err=True,
        )


async def evaluate(
    contract: AgentContract,
    scenarios: Sequence[Scenario],
    agent: Path,
    *,
    judge: SingleJudge | None,
    config: PipelineConfig,
    boundary: ProxyBoundary | None,
    runner: Runner | None = None,
    env: dict[str, str] | None = None,
) -> SuiteResult:
    """The suite with the agent in ``runner``, by default a subprocess of this machine."""
    try:
        async with boundary or contextlib.nullcontext():
            return await run_scenarios(
                contract,
                scenarios,
                agent,
                runner=runner or _runner.subprocess_runner(),
                judge=judge,
                config=config,
                env=env,
                boundary=boundary,
            )
    finally:
        if judge is not None and isinstance(judge.backend, DirectBackend):
            await judge.backend.aclose()


REPORTS = (
    ("report.json", ReportFormat.JSON),
    ("report.md", ReportFormat.MARKDOWN),
    ("report.html", ReportFormat.HTML),
)


def finish(result: SuiteResult, out_dir: Path, *, judged: bool, agent_cost: bool) -> None:
    """Write the reports, print a summary and exit with 1 when the suite does not pass."""
    for name, fmt in REPORTS:
        (out_dir / name).write_text(render(result, fmt), encoding="utf-8")
    name = result.runs[0].record.contract.name
    rate, threshold = result.summary.pass_rate.value, result.config.threshold
    verdict = "passed" if result.passed else "failed"
    mark = typer.style("✓", fg="green") if result.passed else typer.style("✗", fg="red")
    typer.echo(f"{mark} {name} {verdict}: pass rate {rate:.1%}, threshold {threshold:.1%}")
    cost = f"${result.cost_usd:.4f}"
    if not agent_cost:
        cost += " without the agent's LLM calls, which only --record sees"
    typer.echo(f"  {len(result.runs)} runs, cost {cost}")
    if result.stopped_by_budget:
        typer.echo(f"  stopped by the budget after {result.runs[-1].repeat + 1} rounds")
    if not judged:
        typer.echo("  without a judge: its policies and tasks were not checked")
    if result.unscored:
        count = len(result.unscored)
        typer.echo(f"  {count} scenarios with no task that nothing scored, out of the pass rate")
        if errors := result.judge_errors():
            typer.echo(f"  in their runs, {no_verdict(errors)}")
    typer.echo(f"  reports in {out_dir}")
    if not result.passed:
        raise typer.Exit(1)
