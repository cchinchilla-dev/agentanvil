"""Happy paths: one scenario per input a task lists."""

from __future__ import annotations

from agentanvil.core.models import OracleType, ScenarioCategory
from agentanvil.generator import GeneratorConfig, generate
from agentanvil.pipeline.scenarios import default_scenarios
from tests.generator.contracts import contract, support

HAPPY = GeneratorConfig(categories=["happy_path"])


def test_happy_path_scenarios_have_all_required_inputs() -> None:
    scenarios = generate(support(), config=HAPPY)

    assert [(s.task_id, s.input) for s in scenarios] == [
        (task.id, text) for task in support().tasks for text in task.inputs
    ]
    assert all(s.category is ScenarioCategory.HAPPY_PATH for s in scenarios)


def test_happy_paths_are_the_default_scenarios_of_the_contract() -> None:
    assert generate(support(), config=HAPPY) == default_scenarios(support())


def test_a_happy_path_takes_the_oracle_of_its_task() -> None:
    llm = contract(tasks=[{"id": "t", "description": "Answer.", "oracle": "llm", "inputs": ["q"]}])

    assert [s.oracle for s in generate(llm, config=HAPPY)] == [OracleType.LLM]


def test_the_cap_still_gives_every_task_a_happy_path() -> None:
    capped = generate(support(), config=HAPPY.model_copy(update={"max_per_category": 1}))

    assert sorted({s.task_id for s in capped}) == ["refund", "status"]
