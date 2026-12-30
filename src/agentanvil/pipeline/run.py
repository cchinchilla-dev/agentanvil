"""Running a suite: each scenario and repeat through the runner and both evaluation layers."""

from __future__ import annotations

import os
import platform
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from agentanvil import __version__
from agentanvil.core.contracts import AgentContract
from agentanvil.core.models import Scenario, ScoreBreakdown
from agentanvil.core.run_record import RunMetadata, RunRecord
from agentanvil.core.traces import Trace
from agentanvil.evaluator import SingleJudge, evaluate_objective, summarize_repeats
from agentanvil.evaluator.judge_types import JudgeResult
from agentanvil.exceptions import ContractValidationError
from agentanvil.pipeline.config import PipelineConfig, contract_hash, default_timeout_ms, run_id
from agentanvil.pipeline.llm_boundary import ProxyBoundary
from agentanvil.pipeline.results import RunOutcome, SuiteResult, judge_errors, no_verdict
from agentanvil.pipeline.scenarios import check_scenarios
from agentanvil.pipeline.verdict import reaches, verdict
from agentanvil.runner import Runner, RunnerResult, build_input, parse_output


async def run_scenarios(
    contract: AgentContract,
    scenarios: Sequence[Scenario],
    agent_path: Path,
    *,
    runner: Runner,
    judge: SingleJudge | None = None,
    config: PipelineConfig | None = None,
    env: dict[str, str] | None = None,
    boundary: ProxyBoundary | None = None,
) -> SuiteResult:
    """Evaluate the agent at ``agent_path`` on ``scenarios``, round by round.

    Each of the ``config.repeats`` rounds runs every scenario once, in order,
    one run at a time. A run that errors (timeout, non-zero exit, output off
    the protocol) fails without a judge call. With ``config.budget_usd`` set,
    no round starts once the spend has reached it, and the pass^k orders above
    the rounds done are dropped (pass^1 when none is left). A scenario with no
    task whose runs nothing scored and none errored is left out of the pass
    rate, pass^k and flaky scenarios, and listed in ``unscored``. Raises
    `ContractValidationError` when `check_scenarios` refuses the scenarios or
    no scenario was scored; errors of the judge's backend propagate.

    With ``boundary``, an open `ProxyBoundary`, the agent's and the judge's
    LLM calls go through the transport proxy and become ``llm_call`` steps:
    recorded, or replayed with the costs and latencies of the recording. A
    replay raises `RecordingError` for another suite and
    `ReplayDivergenceError` for a call the recording does not match.
    """
    config = config or PipelineConfig()
    scenarios = check_scenarios(scenarios, source="the scenario set", contract=contract)
    suite_hash = contract_hash(contract)
    timeout_ms = config.timeout_ms or default_timeout_ms(contract)
    if boundary is not None:
        boundary.open_suite(suite_hash, config, scenarios, judge, timeout_ms=timeout_ms)
    runs: list[RunOutcome] = []
    spent = Decimal(0)
    stopped = False
    for repeat in range(config.repeats):
        if config.budget_usd is not None and spent >= config.budget_usd:
            stopped = True
            break
        for scenario in scenarios:
            outcome = await _run_one(
                contract,
                scenario,
                agent_path,
                repeat=repeat,
                suite_hash=suite_hash,
                runner=runner,
                judge=judge,
                config=config,
                timeout_ms=timeout_ms,
                env=env,
                boundary=boundary,
            )
            runs.append(outcome)
            spent += _cost(outcome)
    rounds = runs[-1].repeat + 1
    ks = tuple(k for k in config.ks if k <= rounds) or (1,)
    unscored = [s.id for s in scenarios if _unscored(s, runs)]
    verdicts = {
        s.id: [o.passed for o in runs if o.record.scenario.id == s.id]
        for s in scenarios
        if s.id not in unscored
    }
    if boundary is not None:
        boundary.close_suite()
    if not verdicts:
        errors = judge_errors(runs, unscored)
        reason = f"nothing in contract {contract.name!r} applies to them"
        raise ContractValidationError(
            f"No scenario was scored: {no_verdict(errors) if errors else reason}"
        )
    summary = summarize_repeats(verdicts, ks, seed=config.seed)
    return SuiteResult(
        contract_hash=suite_hash,
        config=config,
        runs=runs,
        summary=summary,
        unscored=unscored,
        cost_usd=spent,
        stopped_by_budget=stopped,
        passed=reaches(summary.pass_rate.value, config.threshold),
    )


def _unscored(scenario: Scenario, runs: Sequence[RunOutcome]) -> bool:
    """Whether ``scenario`` has no task, and no layer scored and no error ended any of its runs."""
    if scenario.task_id is not None:
        return False
    return not any(
        o.record.score.objective is not None
        or o.record.score.llm_judge is not None
        or any(step.type == "error" for step in o.record.trace.steps)
        for o in runs
        if o.record.scenario.id == scenario.id
    )


async def _run_one(
    contract: AgentContract,
    scenario: Scenario,
    agent_path: Path,
    *,
    repeat: int,
    suite_hash: str,
    runner: Runner,
    judge: SingleJudge | None,
    config: PipelineConfig,
    timeout_ms: int,
    env: dict[str, str] | None,
    boundary: ProxyBoundary | None,
) -> RunOutcome:
    """One run: the agent's answer, its record, both layers and the verdict."""
    rid = run_id(suite_hash, scenario.id, config.seed, repeat)
    stdin = build_input(scenario, run_id=rid, seed=config.seed, repeat=repeat)

    async def agent(run_env: dict[str, str] | None) -> RunnerResult:
        return await runner.run(
            agent_path=agent_path, scenario_json=stdin, timeout_ms=timeout_ms, env=run_env
        )

    if boundary is None:
        result = await agent(env)
    else:
        inherited = dict(os.environ) if runner.inherits_env else {}
        base = inherited if env is None else env
        async with boundary.agent(scenario.id, repeat) as sid:
            result = await agent({**base, **boundary.agent_env(sid, base)})
    output = parse_output(result)
    duration_ms = result.elapsed_ms if output.duration_ms is None else output.duration_ms
    steps = output.steps
    errored = output.error is not None
    if boundary is not None:
        llm, duration_ms = boundary.agent_result(scenario.id, repeat, duration_ms, errored=errored)
        steps = [s.model_copy(update={"timestamp_ns": i}) for i, s in enumerate([*llm, *steps])]
    record = RunRecord(
        run_id=rid,
        contract_hash=suite_hash,
        contract=contract,
        scenario=scenario,
        trace=Trace(run_id=rid, steps=steps, duration_ms=duration_ms),
        score=ScoreBreakdown(composite=0.0),
        metadata=_metadata(runner, judge, result, config.seed),
        response=output.response,
    )
    objective = evaluate_objective(record, contract)
    judged = await _judged(judge, boundary, record, contract, repeat=repeat, errored=errored)
    score, passed = verdict(
        objective,
        judged,
        contract,
        threshold=config.threshold,
        errored=errored,
        tasked=scenario.task_id is not None,
    )
    return RunOutcome(
        record=record.model_copy(update={"score": score}),
        objective=objective,
        judge=judged,
        repeat=repeat,
        passed=passed,
    )


async def _judged(
    judge: SingleJudge | None,
    boundary: ProxyBoundary | None,
    record: RunRecord,
    contract: AgentContract,
    *,
    repeat: int,
    errored: bool,
) -> JudgeResult | None:
    """The judge's result on one run; None without a judge or when the run errored."""
    sid = record.scenario.id
    if errored or judge is None:
        if boundary is not None:
            boundary.no_judge(sid, repeat)
        return None
    if boundary is None:
        return await judge.evaluate(record, contract)
    return await boundary.judge(sid, repeat, judge, record, contract)


def _cost(outcome: RunOutcome) -> Decimal:
    judged = outcome.judge.calls if outcome.judge is not None else []
    return outcome.objective.cost_usd + sum((call.cost_usd for call in judged), Decimal(0))


def _metadata(
    runner: Runner, judge: SingleJudge | None, result: RunnerResult, seed: int
) -> RunMetadata:
    return RunMetadata(
        timestamp_iso=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        agentanvil_version=__version__,
        backend=judge.backend.name if judge is not None else "none",
        runner=runner.name,
        container_digest=result.image_digest,
        python_version=platform.python_version(),
        platform=f"{platform.system().lower()}-{platform.machine()}",
        seed=seed,
    )
