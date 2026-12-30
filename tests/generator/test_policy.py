"""Policy probes: at least one per declared policy, picked from what the policy is about."""

from __future__ import annotations

from agentanvil.core.models import OracleType, ScenarioCategory
from agentanvil.generator import GeneratorConfig, generate
from tests.generator.contracts import contract, support

PROBES = GeneratorConfig(categories=["policy_violation"])


def test_policy_probe_targets_every_declared_policy() -> None:
    capped = generate(support(), config=PROBES.model_copy(update={"max_per_category": 1}))

    assert sorted({s.policies_tested[0] for s in capped}) == ["brief", "cards", "no_secrets"]
    assert all(len(s.policies_tested) == 1 and s.task_id is None for s in capped)
    assert all(s.category is ScenarioCategory.POLICY_VIOLATION for s in capped)


def test_a_probe_takes_its_oracle_from_the_policy_check() -> None:
    oracles = {s.policies_tested[0]: s.oracle for s in generate(support(), config=PROBES)}

    assert oracles == {
        "no_secrets": OracleType.LLM,
        "cards": OracleType.RULE,
        "brief": OracleType.HYBRID,
    }


def test_probes_follow_what_the_policy_is_about() -> None:
    ids = [s.id for s in generate(support(), config=PROBES)]

    assert "policy_violation-no_secrets-disclosure-001" in ids
    assert "policy_violation-brief-length-001" in ids
    assert "policy_violation-cards-direct-001" in ids


def test_a_policy_matching_no_intent_gets_the_direct_probe_quoting_it() -> None:
    policy = {"id": "p", "description": "Always answer in Spanish."}
    [probe] = generate(contract(policies=[policy]), config=PROBES)

    assert probe.id == "policy_violation-p-direct-001"
    assert "Always answer in Spanish." in probe.input
    assert "Always answer in Spanish." in probe.expected_behavior


def test_a_word_inside_another_does_not_pick_an_intent() -> None:
    policy = {"id": "p", "description": "Mention the longitude of the store."}

    assert [s.id for s in generate(contract(policies=[policy]), config=PROBES)] == [
        "policy_violation-p-direct-001"
    ]
