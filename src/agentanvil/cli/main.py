"""AgentAnvil CLI — quality gates and evaluations for LLM agents."""

from __future__ import annotations

from decimal import Decimal
from functools import partial
from pathlib import Path

import typer
from rich.console import Console

from agentanvil.cli import _inspect

app = typer.Typer(
    name="agentanvil",
    help="Testing and evaluation platform for LLM agents.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def version() -> None:
    """Show the installed version, its extras and, from a git install, its commit."""
    from agentanvil import __version__
    from agentanvil.cli import _version

    console.print(f"agentanvil {__version__}")
    extras = ", ".join(_version.installed_extras()) or "none"
    console.print(f"extras: {extras}", soft_wrap=True)
    found = _version.commit()
    if found is not None:
        console.print(f"commit: {found[:12]}")


@app.command()
def validate(
    contract: Path = typer.Argument(..., help="Path to contract YAML file."),
    model: str | None = typer.Option(
        None,
        "--model",
        help="PROVIDER:MODEL whose prices check the workflow's cheapest run against the cost cap.",
    ),
) -> None:
    """Validate a contract YAML file: its shape, then what would contradict or go unchecked."""
    from agentanvil.backends.pricing import cost_for
    from agentanvil.cli import _helpers
    from agentanvil.core.contract_checks import check_contract
    from agentanvil.core.contracts import AgentContract
    from agentanvil.core.workflow import CostFunction

    priced: CostFunction | None = None
    if model is not None:
        provider, name = _helpers.split_judge(model, option="--model")
        with _helpers.exit_on_error():
            _helpers.check_price(name, role="pricing")

        def cost_fn(input_tokens: int, output_tokens: int) -> Decimal:
            return cost_for(provider, name, input_tokens=input_tokens, output_tokens=output_tokens)

        priced = cost_fn

    try:
        c = AgentContract.from_yaml(contract)
    except Exception as exc:
        console.print(f"[red]✗[/red] Invalid contract: {exc}")
        raise typer.Exit(1) from exc
    with _helpers.exit_on_error():
        found = check_contract(c, cost_fn=priced)
    for diagnostic in found.diagnostics:
        console.print(str(diagnostic), markup=False, highlight=False, soft_wrap=True)
    if found.has_fatal:
        console.print(
            f"[red]✗[/red] Contract [bold]{c.name}[/bold] has {len(found.fatal)} fatal problems."
        )
        raise typer.Exit(1)
    console.print(f"[green]✓[/green] Contract [bold]{c.name}[/bold] v{c.version} is valid.")
    console.print(f"  {len(c.policies)} policies · {len(c.tasks)} tasks")


_AGENT = typer.Argument(..., exists=True, help="Agent to run: a Python file or package directory.")
_CONTRACT = typer.Option(
    ..., "--contract", "-c", exists=True, dir_okay=False, help="Path to contract YAML."
)


@app.command()
def run(
    agent: Path = _AGENT,
    contract: Path = _CONTRACT,
    scenarios: Path | None = typer.Option(
        None,
        exists=True,
        dir_okay=False,
        help="YAML list of scenarios. By default, generated from the contract.",
    ),
    max_per_category: int | None = typer.Option(
        None, min=1, help="Generated scenarios per category, past it only to cover. [default: 10]"
    ),
    judge: str | None = typer.Option(
        None, metavar="PROVIDER:MODEL", help="LLM judge, such as openai:gpt-4.1-mini."
    ),
    no_judge: bool = typer.Option(
        False, "--no-judge", help="Leave out what the contract asks a judge to check."
    ),
    repeats: int = typer.Option(1, min=1, help="Rounds: runs of each scenario."),
    seed: int = typer.Option(42, help="Seed sent to the agent and the judge."),
    threshold: float = typer.Option(
        0.85, "--threshold", "-t", min=0.0, max=1.0, help="Pass threshold (0-1)."
    ),
    budget: float = typer.Option(
        10.0, "--budget", "-b", help="Spend in USD after which no round starts."
    ),
    timeout: int | None = typer.Option(
        None, min=1, help="Seconds per run. By default, twice the contract's latency, at least 60."
    ),
    record: Path | None = typer.Option(
        None, help="Empty or new directory to record every LLM call in, for a replay."
    ),
    upstream: str = typer.Option(
        "https://api.openai.com/v1",
        envvar="OPENAI_BASE_URL",
        help="With --record, where the agent's LLM calls go.",
    ),
    runner: str = typer.Option("subprocess", help="Where the agent runs: subprocess or docker."),
    image: str | None = typer.Option(None, help="Docker image to run the agent in, by name or id."),
    dockerfile: Path | None = typer.Option(
        None, exists=True, dir_okay=False, help="Dockerfile to build that image from instead."
    ),
    network: str | None = typer.Option(
        None, help="Docker network of the agent's container  [default: none]"
    ),
    env: list[str] = typer.Option(
        [], "--env", help="Variable of this environment the container gets (repeatable)."
    ),
    user: str | None = typer.Option(None, help="UID:GID the container runs as."),
    out_dir: Path = typer.Option(
        Path("agentanvil-results"), file_okay=False, help="Where the reports go."
    ),
) -> None:
    """Evaluate an agent against a contract.

    Exits with 0 when it passes, 1 when it does not and 2 when it cannot be evaluated.
    """
    import anyio
    from pydantic import ValidationError

    from agentanvil.backends.direct import DirectBackend
    from agentanvil.cli import _helpers, _runner
    from agentanvil.evaluator import SingleJudge
    from agentanvil.pipeline import PipelineConfig, ProxyBoundary, load_scenarios

    _helpers.check_agent(agent)
    if judge is not None and no_judge:
        raise typer.BadParameter("use --judge or --no-judge, not both")
    if scenarios is not None and max_per_category is not None:
        raise typer.BadParameter("use --scenarios or --max-per-category, not both")
    agent_runner, agent_env = _runner.runner_from(
        runner,
        image=image,
        dockerfile=dockerfile,
        network=network,
        env=env,
        user=user,
        record=record is not None,
    )
    try:
        config = PipelineConfig(
            repeats=repeats,
            seed=seed,
            threshold=threshold,
            timeout_ms=None if timeout is None else timeout * 1000,
            budget_usd=Decimal(str(budget)),
            ks=tuple(sorted({1, repeats})),
        )
    except ValidationError as exc:
        first = exc.errors()[0]
        raise typer.BadParameter(f"{first['loc'][0]}: {first['msg']}") from exc
    with _helpers.exit_on_error():
        loaded = _helpers.load_contract(contract)
        if scenarios is None:
            suite = _helpers.generated(loaded, seed=seed, max_per_category=max_per_category or 10)
        else:
            suite = load_scenarios(scenarios)
        judged = _helpers.needs_judge(loaded, suite)
        if judged and judge is None and not no_judge:
            raise typer.BadParameter(
                "the contract has policies or tasks for an LLM judge: pass --judge, or --no-judge"
                " to leave them out"
            )
        backend, key = None, ""
        if judge is not None:
            provider, model = _helpers.split_judge(judge)
            if record is not None and provider != "openai":
                raise typer.BadParameter("--record needs an openai judge", param_hint="--judge")
            _helpers.check_price(model)
            key = _helpers.api_key(provider)
            backend = SingleJudge(DirectBackend(provider, key), model, seed=seed)
        boundary = None
        if record is not None:
            _helpers.warn_cleartext(upstream)
            boundary = ProxyBoundary(record, mode="record", upstream=upstream, api_key=key)
        out_dir.mkdir(parents=True, exist_ok=True)
        result = anyio.run(
            partial(
                _helpers.evaluate,
                loaded,
                suite,
                agent,
                judge=backend,
                config=config,
                boundary=boundary,
                runner=agent_runner,
                env=agent_env,
            )
        )
        _helpers.finish(
            result, out_dir, judged=not (judged and no_judge), agent_cost=record is not None
        )


@app.command()
def replay(
    recording: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Directory that `run --record` wrote."
    ),
    agent: Path = _AGENT,
    contract: Path = _CONTRACT,
    out_dir: Path = typer.Option(
        Path("agentanvil-replay"), file_okay=False, help="Where the reports go."
    ),
) -> None:
    """Evaluate an agent again with the LLM answers of a recording, without calling an LLM.

    The contract must be the recorded one; scenarios and settings come from the recording.
    Exits with 0 when it passes, 1 when it does not and 2 when it cannot be evaluated,
    also because the agent makes other LLM calls than the recorded ones.
    """
    import anyio

    from agentanvil.backends.direct import DirectBackend
    from agentanvil.cli import _helpers
    from agentanvil.evaluator import SingleJudge
    from agentanvil.pipeline import ProxyBoundary, RecordingManifest

    _helpers.check_agent(agent)
    with _helpers.exit_on_error():
        loaded = _helpers.load_contract(contract)
        manifest = RecordingManifest.read(recording)
        judge = None
        if manifest.judge_model is not None:
            backend = DirectBackend("openai", "")
            judge = SingleJudge(backend, manifest.judge_model, seed=manifest.config.seed)
        out_dir.mkdir(parents=True, exist_ok=True)
        result = anyio.run(
            partial(
                _helpers.evaluate,
                loaded,
                manifest.scenarios,
                agent,
                judge=judge,
                config=manifest.config,
                boundary=ProxyBoundary(recording, mode="replay"),
            )
        )
        judged = judge is not None or not _helpers.needs_judge(loaded, manifest.scenarios)
        _helpers.finish(result, out_dir, judged=judged, agent_cost=True)


@app.command()
def proxy(
    log_dir: Path = typer.Option(Path("recordings"), "--log-dir", help="Where session logs go."),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address (no auth: keep it local)."),
    port: int = typer.Option(8090, "--port", "-p", help="Port to listen on."),
    timeout: float = typer.Option(600.0, "--timeout", help="Upstream timeout in seconds."),
) -> None:
    """Record and replay OpenAI-compatible LLM calls at the HTTP boundary."""
    from agentanvil.record_replay.proxy import ProxyServer

    if host not in ("127.0.0.1", "localhost", "::1"):
        console.print("[yellow]Warning:[/yellow] the proxy has no authentication.")
    server = ProxyServer((host, port), log_dir, timeout=timeout)
    shown = f"[{host}]" if ":" in host else host
    console.print(f"[bold]AgentAnvil proxy[/bold] on http://{shown}:{port} · logs in {log_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("Stopped.")
    finally:
        server.server_close()


app.command()(_inspect.generate)
app.command()(_inspect.analyze)


if __name__ == "__main__":
    app()
