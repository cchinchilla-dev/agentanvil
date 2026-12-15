"""Suite settings, contract hash, run ids and the threshold rule."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agentanvil.core.contracts import AgentContract, Constraints, Task
from agentanvil.core.models import Scenario, ScenarioCategory
from agentanvil.pipeline import PipelineConfig, contract_hash, run_id, run_scenarios
from agentanvil.pipeline.verdict import reaches
from agentanvil.runner import RunnerResult
from tests.pipeline.fakes import FakeRunner, answered


@pytest.mark.parametrize("ks", [(), (0,), (3,)], ids=["empty", "zero", "above-repeats"])
def test_ks_must_lie_between_one_and_repeats(ks: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="ks must lie between 1 and repeats=2"):
        PipelineConfig(repeats=2, ks=ks)


def test_contract_hash_ignores_fields_left_at_their_default() -> None:
    bare = AgentContract(name="x")
    explicit = AgentContract(name="x", version="1.0", constraints=Constraints(), tasks=[])
    assert contract_hash(bare) == contract_hash(explicit)
    assert contract_hash(bare).startswith("sha256:")


@pytest.mark.parametrize(
    "changed",
    [
        AgentContract(name="y"),
        AgentContract(name="x", version="1.1"),
        AgentContract(name="x", constraints=Constraints(max_latency_ms=500)),
        AgentContract(name="x", tasks=[Task(id="t", description="d")]),
    ],
    ids=["name", "version", "constraint", "task"],
)
def test_contract_hash_changes_when_a_field_is_set(changed: AgentContract) -> None:
    assert contract_hash(changed) != contract_hash(AgentContract(name="x"))


def test_run_id_changes_with_each_of_its_inputs() -> None:
    base = run_id("sha256:a", "s", 42, 0)
    others = [
        run_id("sha256:b", "s", 42, 0),
        run_id("sha256:a", "t", 42, 0),
        run_id("sha256:a", "s", 43, 0),
        run_id("sha256:a", "s", 42, 1),
    ]
    assert base == run_id("sha256:a", "s", 42, 0)
    assert len({base, *others}) == 5


@pytest.mark.parametrize(
    ("value", "threshold", "expected"),
    [
        ((1.0 + (0.7 + 0.7 + 0.7) / 3) / 2, 0.85, True),
        (0.85 - 1e-6, 0.85, False),
        (0.9, 0.85, True),
    ],
    ids=["rounded-mean", "below", "above"],
)
def test_reaches_forgives_float_rounding_only(
    value: float, threshold: float, expected: bool
) -> None:
    assert reaches(value, threshold) is expected


async def test_a_suite_exactly_at_the_threshold_passes() -> None:
    contract = AgentContract(
        name="x", tasks=[Task(id="t", description="Say ok.", output_pattern="ok")]
    )
    scenarios = [
        Scenario(
            id=sid,
            input="hi",
            expected_behavior="ok",
            category=ScenarioCategory.HAPPY_PATH,
            task_id="t",
        )
        for sid in ("a", "b", "c")
    ]
    failing = {("a", 3), ("a", 4), ("c", 4)}

    def script(stdin: dict[str, Any]) -> RunnerResult:
        key = (stdin["scenario_id"], stdin["context"]["repeat"])
        return answered("no" if key in failing else "ok")

    suite = await run_scenarios(
        contract,
        scenarios,
        Path("agent.py"),
        runner=FakeRunner(script),
        config=PipelineConfig(repeats=5, threshold=0.8),
    )
    assert [s.successes for s in suite.summary.scenarios] == [3, 5, 4]
    assert suite.summary.pass_rate.value != 0.8
    assert suite.passed
