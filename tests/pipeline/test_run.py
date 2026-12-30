"""`run_scenarios` over a scripted runner: order, ids, timeouts, latency, errors, budget."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from agentanvil.backends.types import LLMResponse, Message
from agentanvil.core.contracts import (
    AgentContract,
    Constraints,
    OracleType,
    Policy,
    PolicyCheck,
    Task,
)
from agentanvil.core.models import Scenario, ScenarioCategory
from agentanvil.evaluator import SingleJudge
from agentanvil.exceptions import BackendError, ContractValidationError
from agentanvil.pipeline import (
    PipelineConfig,
    SuiteResult,
    contract_hash,
    run_id,
    run_scenarios,
)
from agentanvil.reporter import ReportFormat, render
from agentanvil.runner import RunnerResult
from tests.evaluator.judges import PASS, JudgeBackend, answer
from tests.pipeline.fakes import FakeRunner, answered

AGENT = Path("agent.py")
POLITE = Policy(id="polite", description="Be polite.")  # for a judge only
CARD = Policy(id="no-card", description="No cards.", check=PolicyCheck.RULE, pattern=r"\d{16}")
UNCHECKED = AgentContract(name="r", policies=[POLITE])
CONTRACT = AgentContract(name="r", policies=[POLITE, CARD])  # every run is scored


def scenario(sid: str) -> Scenario:
    return Scenario(
        id=sid, input=f"input {sid}", expected_behavior="x", category=ScenarioCategory.HAPPY_PATH
    )


SCENARIOS = [scenario("a"), scenario("b")]


async def test_runs_every_scenario_once_per_round_in_order() -> None:
    runner = FakeRunner(answered())
    suite = await run_scenarios(
        CONTRACT, SCENARIOS, AGENT, runner=runner, config=PipelineConfig(repeats=2, seed=7)
    )
    order = [(c["stdin"]["scenario_id"], c["stdin"]["context"]["repeat"]) for c in runner.calls]
    assert order == [("a", 0), ("b", 0), ("a", 1), ("b", 1)]
    assert [(o.record.scenario.id, o.repeat) for o in suite.runs] == order
    assert {c["stdin"]["context"]["seed"] for c in runner.calls} == {7}
    assert [s.runs for s in suite.summary.scenarios] == [2, 2]


async def test_run_ids_depend_on_contract_scenario_seed_and_repeat() -> None:
    runner = FakeRunner(answered())
    suite = await run_scenarios(
        CONTRACT, SCENARIOS, AGENT, runner=runner, config=PipelineConfig(repeats=2)
    )
    ids = [o.record.run_id for o in suite.runs]
    assert ids == [c["stdin"]["context"]["run_id"] for c in runner.calls]
    assert len(set(ids)) == 4
    assert ids[0] == run_id(contract_hash(CONTRACT), "a", 42, 0)
    assert ids[0].startswith("run_") and len(ids[0]) == 20
    again = await run_scenarios(
        CONTRACT, SCENARIOS, AGENT, runner=FakeRunner(answered()), config=PipelineConfig(repeats=2)
    )
    assert [o.record.run_id for o in again.runs] == ids
    assert run_id(contract_hash(CONTRACT), "a", 43, 0) != ids[0]


@pytest.mark.parametrize(
    ("limit", "config", "expected"),
    [
        (None, PipelineConfig(), 60_000),
        (40_000, PipelineConfig(), 80_000),
        (100, PipelineConfig(), 60_000),
        (40_000, PipelineConfig(timeout_ms=5), 5),
    ],
    ids=["no-limit", "twice-the-limit", "floor", "configured"],
)
async def test_run_timeout(limit: int | None, config: PipelineConfig, expected: int) -> None:
    contract = CONTRACT.model_copy(update={"constraints": Constraints(max_latency_ms=limit)})
    runner = FakeRunner(answered())
    await run_scenarios(contract, SCENARIOS[:1], AGENT, runner=runner, config=config)
    assert runner.calls[0]["timeout_ms"] == expected


async def test_env_reaches_the_runner() -> None:
    runner = FakeRunner(answered())
    await run_scenarios(CONTRACT, SCENARIOS[:1], AGENT, runner=runner, env={"MODE": "replay"})
    assert runner.calls[0]["env"] == {"MODE": "replay"}


@pytest.mark.parametrize(
    ("result", "latency"),
    [(answered(metadata={"duration_ms": 7}, elapsed_ms=40), 7), (answered(elapsed_ms=40), 40)],
    ids=["agent-reported", "elapsed"],
)
async def test_latency_is_the_agents_own_duration_else_the_elapsed_time(
    result: RunnerResult, latency: int
) -> None:
    suite = await run_scenarios(CONTRACT, SCENARIOS[:1], AGENT, runner=FakeRunner(result))
    run = suite.runs[0]
    assert run.record.trace.duration_ms == latency
    assert run.objective.latency_ms == latency


async def test_an_errored_run_fails_without_asking_the_judge() -> None:
    backend = JudgeBackend(answer(PASS))
    crashed = RunnerResult(stdout="", stderr="boom", exit_code=3, elapsed_ms=5, timed_out=False)
    suite = await run_scenarios(
        CONTRACT, SCENARIOS[:1], AGENT, runner=FakeRunner(crashed), judge=SingleJudge(backend, "j")
    )
    run = suite.runs[0]
    assert backend.calls == []
    assert (run.judge, run.passed, run.record.score.composite) == (None, False, 0.0)
    assert run.record.trace.steps[-1].error is not None


class CaseScores(JudgeBackend):
    """Scores 0.9 the run whose response is "case A" and 0.1 any other."""

    def __init__(self) -> None:
        super().__init__(answer(PASS))

    async def complete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        await super().complete(messages, **kwargs)
        good = "case A" in str(messages[-1].content)
        return answer(PASS if good else PASS | {"verdict": "fail", "score": 0.1})


async def test_the_judge_scores_each_run_and_the_suite_takes_the_pass_rate() -> None:
    def script(stdin: dict[str, Any]) -> RunnerResult:
        return answered("case A" if stdin["scenario_id"] == "a" else "case B")

    suite = await run_scenarios(
        UNCHECKED,
        SCENARIOS,
        AGENT,
        runner=FakeRunner(script),
        judge=SingleJudge(CaseScores(), "j"),
        config=PipelineConfig(threshold=0.5),
    )
    assert [o.passed for o in suite.runs] == [True, False]
    assert [o.record.score.composite for o in suite.runs] == [0.9, 0.1]
    assert suite.summary.pass_rate.value == 0.5
    assert suite.passed
    assert suite.cost_usd == Decimal("0.0042")


async def test_metadata_names_the_judge_backend_runner_and_image() -> None:
    result = answered().model_copy(update={"image_digest": "sha256:abc"})
    judge = SingleJudge(JudgeBackend(answer(PASS)), "j")
    suite = await run_scenarios(
        CONTRACT, SCENARIOS[:1], AGENT, runner=FakeRunner(result), judge=judge
    )
    meta = suite.runs[0].record.metadata
    assert (meta.backend, meta.runner, meta.container_digest, meta.seed) == (
        "fake",
        "fake",
        "sha256:abc",
        42,
    )
    alone = await run_scenarios(CONTRACT, SCENARIOS[:1], AGENT, runner=FakeRunner(answered()))
    assert alone.runs[0].record.metadata.backend == "none"


async def test_duplicate_scenario_ids_are_refused_before_any_run() -> None:
    runner = FakeRunner(answered())
    with pytest.raises(ContractValidationError, match="duplicate scenario id"):
        await run_scenarios(CONTRACT, [scenario("a"), scenario("A")], AGENT, runner=runner)
    assert runner.calls == []


async def test_judge_backend_errors_propagate() -> None:
    class Down(JudgeBackend):
        async def complete(self, *args: Any, **kwargs: Any) -> Any:
            raise BackendError("judge down")

    judge = SingleJudge(Down(answer(PASS)), "j")
    with pytest.raises(BackendError, match="judge down"):
        await run_scenarios(
            CONTRACT, SCENARIOS[:1], AGENT, runner=FakeRunner(answered()), judge=judge
        )


async def test_a_task_the_contract_does_not_declare_is_refused_before_any_run() -> None:
    contract = CONTRACT.model_copy(update={"tasks": [Task(id="order-status", description="d")]})
    typo = scenario("a").model_copy(update={"task_id": "Order-Status"})
    runner = FakeRunner(answered())
    with pytest.raises(ContractValidationError, match="names task 'Order-Status'"):
        await run_scenarios(contract, [typo], AGENT, runner=runner)
    assert runner.calls == []


async def test_with_nothing_scored_only_a_scenario_with_a_task_fails() -> None:
    contract = UNCHECKED.model_copy(update={"tasks": [Task(id="order-status", description="d")]})
    tasked = scenario("t").model_copy(update={"task_id": "order-status"})
    suite = await run_scenarios(
        contract, [scenario("a"), tasked], AGENT, runner=FakeRunner(answered())
    )
    assert [(o.record.scenario.id, o.passed) for o in suite.runs] == [("a", True), ("t", False)]
    assert suite.unscored == ["a"]
    assert ([s.scenario_id for s in suite.summary.scenarios], suite.passed) == (["t"], False)


async def test_unscored_scenarios_do_not_raise_the_pass_rate() -> None:
    contract = UNCHECKED.model_copy(
        update={"tasks": [Task(id="greet", description="d", output_pattern="(?:hi|hey)!")]}
    )
    tasks = [
        scenario(f"t{i}").model_copy(update={"input": text, "task_id": "greet"})
        for i, text in enumerate(["hi", "hey", "hello"])
    ]
    edges = [scenario(f"e{i}") for i in range(4)]

    def script(stdin: dict[str, Any]) -> RunnerResult:
        return answered(stdin["inputs"]["input"] + "!")

    runner, config = FakeRunner(script), PipelineConfig(repeats=2)
    suite = await run_scenarios(contract, [*tasks, *edges], AGENT, runner=runner, config=config)
    assert suite.unscored == ["e0", "e1", "e2", "e3"]
    assert suite.summary.pass_rate.value == pytest.approx(2 / 3)
    assert [s.scenario_id for s in suite.summary.scenarios] == ["t0", "t1", "t2"]
    assert not suite.passed
    assert len(suite.runs) == 14


async def test_a_scenario_with_no_task_that_errored_counts_and_fails() -> None:
    def script(stdin: dict[str, Any]) -> RunnerResult:
        if stdin["scenario_id"] == "b":
            return RunnerResult(
                stdout="", stderr="boom", exit_code=1, elapsed_ms=1, timed_out=False
            )
        return answered()

    suite = await run_scenarios(UNCHECKED, SCENARIOS, AGENT, runner=FakeRunner(script))
    assert suite.unscored == ["a"]
    assert [(s.scenario_id, s.pass_rate) for s in suite.summary.scenarios] == [("b", 0.0)]


async def test_a_suite_with_nothing_scored_is_refused() -> None:
    with pytest.raises(ContractValidationError, match="No scenario was scored"):
        await run_scenarios(UNCHECKED, SCENARIOS, AGENT, runner=FakeRunner(answered()))


NO_VERDICT = "no verdict: the judge called no tool and returned no text"


async def test_a_judge_without_verdicts_is_named_when_nothing_was_scored() -> None:
    judge = SingleJudge(JudgeBackend(answer()), "j")
    with pytest.raises(ContractValidationError, match="judge gave no verdict in 2 calls"):
        await run_scenarios(UNCHECKED, SCENARIOS, AGENT, runner=FakeRunner(answered()), judge=judge)


async def without_verdicts() -> SuiteResult:
    """A task scenario a rule scores and one with no task, under a judge that gives no verdict."""
    task = Task(id="greet", description="d", oracle=OracleType.RULE, output_pattern="ok")
    contract = UNCHECKED.model_copy(update={"tasks": [task]})
    tasked = scenario("t").model_copy(update={"task_id": "greet"})
    judge = SingleJudge(JudgeBackend(answer()), "j")
    return await run_scenarios(
        contract, [tasked, scenario("a")], AGENT, runner=FakeRunner(answered()), judge=judge
    )


async def test_the_judge_errors_of_unscored_scenarios_reach_the_report() -> None:
    suite = await without_verdicts()
    assert (suite.unscored, suite.judge_errors()) == (["a"], [NO_VERDICT])
    note = f"In their runs, the judge gave no verdict in 1 calls, the first: {NO_VERDICT}."
    assert note in render(suite, ReportFormat.MARKDOWN)
