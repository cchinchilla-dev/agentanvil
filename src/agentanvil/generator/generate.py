"""Scenarios from a contract, the same for the same contract and seed: no clock, no set order."""

from __future__ import annotations

import random
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agentanvil.core.contracts import AgentContract
from agentanvil.core.models import Scenario, ScenarioCategory
from agentanvil.generator.edge_case import edge_cases
from agentanvil.generator.happy_path import happy_paths
from agentanvil.generator.policy import policy_probes
from agentanvil.pipeline.scenarios import check_scenarios

# (kind it covers, task or policy it belongs to, scenario), in the order the contract lists things
Candidates = list[tuple[str, str, Scenario]]
GENERATORS: dict[ScenarioCategory, Callable[[AgentContract], Candidates]] = {
    ScenarioCategory.HAPPY_PATH: happy_paths,
    ScenarioCategory.EDGE_CASE: edge_cases,
    ScenarioCategory.POLICY_VIOLATION: policy_probes,
}


class GeneratorConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    categories: list[ScenarioCategory] = Field(default_factory=lambda: list(GENERATORS))
    max_per_category: int = Field(default=10, ge=1)  # a soft cap: coverage comes first
    seed: int = 42

    @field_validator("categories")
    @classmethod
    def _generated(cls, categories: list[ScenarioCategory]) -> list[ScenarioCategory]:
        unknown = [c.value for c in categories if c not in GENERATORS]
        if unknown:
            raise ValueError(f"no generator for {', '.join(unknown)} in this release")
        return list(dict.fromkeys(categories))


def generate(contract: AgentContract, *, config: GeneratorConfig | None = None) -> list[Scenario]:
    """The scenarios of each category in ``config``, at most ``max_per_category`` each.

    Each kind and each task or policy gets at least one scenario even past the cap; the
    rest of the room goes round robin across tasks or policies, seeded within each one,
    and the result keeps contract order.
    Raises `ContractValidationError` when two scenario ids are equal ignoring case.
    """
    config = config or GeneratorConfig()
    scenarios: list[Scenario] = []
    for category in config.categories:
        rng = random.Random(f"{config.seed}:{category.value}")
        scenarios += _capped(GENERATORS[category](contract), config.max_per_category, rng)
    if not scenarios:
        return []
    return check_scenarios(scenarios, source=f"the generated scenarios of {contract.name!r}")


def _capped(candidates: Candidates, cap: int, rng: random.Random) -> list[Scenario]:
    seen: dict[tuple[int, str], int] = {}
    for n, (kind, owner, _) in enumerate(candidates):
        seen.setdefault((0, kind), n)
        seen.setdefault((1, owner), n)
    chosen = dict.fromkeys(sorted(seen.values()))
    queues: dict[str, list[int]] = {}
    for n, (_, owner, _) in enumerate(candidates):
        if n not in chosen:
            queues.setdefault(owner, []).append(n)
    for queue in queues.values():
        rng.shuffle(queue)
    room = cap - len(chosen)
    while room > 0 and any(queues.values()):
        for queue in queues.values():
            if queue and room > 0:
                chosen[queue.pop()] = None
                room -= 1
    return [scenario for n, (_, _, scenario) in enumerate(candidates) if n in chosen]
