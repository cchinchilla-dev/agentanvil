"""Same contract and seed, same scenarios: in one process and across hash seeds."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from pydantic import ValidationError

from agentanvil.core.models import ScenarioCategory
from agentanvil.generator import GeneratorConfig, generate
from tests.generator.contracts import contract, support

SCRIPT = """
import json
from agentanvil.generator import generate
from tests.generator.contracts import support
print(json.dumps([s.model_dump(mode="json") for s in generate(support())]))
"""


def test_generate_is_deterministic_given_seed() -> None:
    config = GeneratorConfig(seed=7)

    assert generate(support(), config=config) == generate(support(), config=config)


def test_a_different_seed_samples_differently_past_the_coverage() -> None:
    def ids(seed: int) -> tuple[str, ...]:
        config = GeneratorConfig(seed=seed, max_per_category=11)
        return tuple(s.id for s in generate(support(), config=config))

    assert len({ids(n) for n in range(5)}) > 1


def test_generate_does_not_depend_on_the_hash_seed() -> None:
    runs = [
        subprocess.run(
            [sys.executable, "-c", SCRIPT],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2")
    ]

    assert runs[0] == runs[1]
    assert json.loads(runs[0])


def test_generate_produces_at_least_one_per_category() -> None:
    categories = {s.category for s in generate(support())}

    assert categories == {
        ScenarioCategory.HAPPY_PATH,
        ScenarioCategory.EDGE_CASE,
        ScenarioCategory.POLICY_VIOLATION,
    }


def test_generator_config_roundtrip() -> None:
    config = GeneratorConfig(categories=["edge_case", "happy_path"], max_per_category=3, seed=9)

    assert GeneratorConfig.model_validate_json(config.model_dump_json()) == config


def test_only_the_categories_asked_for_are_generated() -> None:
    config = GeneratorConfig(categories=["policy_violation", "policy_violation"])

    assert config.categories == [ScenarioCategory.POLICY_VIOLATION]
    assert {s.category for s in generate(support(), config=config)} == {
        ScenarioCategory.POLICY_VIOLATION
    }


@pytest.mark.parametrize("fields", [{"categories": ["adversarial"]}, {"max_per_category": 0}])
def test_a_config_it_cannot_honour_is_refused(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        GeneratorConfig.model_validate(fields)


def test_a_contract_with_nothing_to_draw_from_gives_no_scenarios() -> None:
    assert generate(contract(tasks=[{"id": "t", "description": "Answer."}])) == []


def test_the_cap_keeps_one_of_each_kind_and_task_then_fills_the_room() -> None:
    config = GeneratorConfig(categories=["edge_case"], max_per_category=10)
    ids = [s.id for s in generate(support(), config=config)]

    kinds = {i.split("-", 2)[2].rsplit("-", 1)[0] for i in ids}
    assert len(ids) == 10
    assert any(i.startswith("edge_case-status-") for i in ids)
    assert {"empty", "missing-field", "over-max-length"} <= kinds
