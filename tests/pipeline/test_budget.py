"""`run_scenarios` under a spend cap: checked between rounds, never inside one."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from agentanvil.core.contracts import AgentContract, Policy, PolicyCheck
from agentanvil.core.models import Scenario, ScenarioCategory
from agentanvil.evaluator import SingleJudge
from agentanvil.pipeline import PipelineConfig, run_scenarios
from tests.evaluator.judges import PASS, JudgeBackend, answer
from tests.pipeline.fakes import FakeRunner, answered

AGENT = Path("agent.py")
CARD = Policy(id="no-card", description="No cards.", check=PolicyCheck.RULE, pattern=r"\d{16}")
CONTRACT = AgentContract(name="r", policies=[Policy(id="polite", description="Be polite."), CARD])
SCENARIOS = [
    Scenario(id=sid, input="hi", expected_behavior="x", category=ScenarioCategory.HAPPY_PATH)
    for sid in ("a", "b")
]


async def test_the_budget_stops_between_rounds_and_drops_higher_ks() -> None:
    config = PipelineConfig(repeats=3, ks=(1, 2, 3), budget_usd=Decimal("0.004"))
    judge = SingleJudge(JudgeBackend(answer(PASS, cost="0.0021")), "j")
    suite = await run_scenarios(
        CONTRACT, SCENARIOS[:1], AGENT, runner=FakeRunner(answered()), judge=judge, config=config
    )
    assert [o.repeat for o in suite.runs] == [0, 1]
    assert suite.stopped_by_budget
    assert sorted(suite.summary.pass_k) == [1, 2]
    assert suite.cost_usd == Decimal("0.0042")


async def test_a_budget_left_unspent_runs_every_round() -> None:
    config = PipelineConfig(repeats=2, ks=(2,), budget_usd=Decimal("1"))
    suite = await run_scenarios(
        CONTRACT, SCENARIOS, AGENT, runner=FakeRunner(answered()), config=config
    )
    assert (len(suite.runs), suite.stopped_by_budget, sorted(suite.summary.pass_k)) == (
        4,
        False,
        [2],
    )


async def test_a_budget_crossed_inside_a_round_lets_that_round_finish() -> None:
    config = PipelineConfig(repeats=3, ks=(1, 2, 3), budget_usd=Decimal("0.005"))
    judge = SingleJudge(JudgeBackend(answer(PASS, cost="0.0021")), "j")
    suite = await run_scenarios(
        CONTRACT, SCENARIOS, AGENT, runner=FakeRunner(answered()), judge=judge, config=config
    )
    assert [(o.record.scenario.id, o.repeat) for o in suite.runs] == [
        ("a", 0),
        ("b", 0),
        ("a", 1),
        ("b", 1),
    ]
    assert [s.runs for s in suite.summary.scenarios] == [2, 2]
    assert (suite.stopped_by_budget, sorted(suite.summary.pass_k)) == (True, [1, 2])


async def test_a_spend_equal_to_the_budget_stops_the_suite() -> None:
    config = PipelineConfig(repeats=2, budget_usd=Decimal("0.0021"))
    judge = SingleJudge(JudgeBackend(answer(PASS, cost="0.0021")), "j")
    suite = await run_scenarios(
        CONTRACT, SCENARIOS[:1], AGENT, runner=FakeRunner(answered()), judge=judge, config=config
    )
    assert ([o.repeat for o in suite.runs], suite.stopped_by_budget) == ([0], True)
