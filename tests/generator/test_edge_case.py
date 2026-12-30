"""Edge cases: text edges for every task, structured ones from an input schema."""

from __future__ import annotations

import json
from pathlib import Path

from agentanvil.core.models import ScenarioCategory
from agentanvil.generator import GeneratorConfig, generate
from agentanvil.generator.edge_case import LONG, MIXED, edge_cases
from tests.generator.contracts import ORDER, SCHEMA, contract, support

EDGES = GeneratorConfig(categories=["edge_case"], max_per_category=100)


def edges(**fields: object) -> dict[str, str]:
    return {s.id: s.input for s in generate(contract(**fields), config=EDGES)}


def refund(first: str, schema: dict[str, object] | None = SCHEMA) -> dict[str, str]:
    task = {"id": "r", "description": "Refund.", "inputs": [first], "input_schema": schema}
    return edges(tasks=[task])


def test_edge_case_includes_missing_field_scenario() -> None:
    assert json.loads(refund(ORDER)["edge_case-r-missing-field-001"]) == {"reason": "broken"}


def test_a_field_the_first_input_leaves_out_gets_no_edges() -> None:
    found = refund('{"order_id": "A1"}')

    assert "edge_case-r-wrong-type-002" not in found
    assert json.loads(found["edge_case-r-null-field-001"]) == {"order_id": None}


def test_edge_case_includes_empty_string_scenario() -> None:
    found = refund("Refund A1.", None)

    assert found["edge_case-r-empty-001"] == ""
    assert found["edge_case-r-blank-001"].strip() == ""


def test_edge_case_includes_max_length_scenario() -> None:
    found = refund(ORDER)

    assert json.loads(found["edge_case-r-at-max-length-001"])["order_id"] == "A1A1A1A1"
    assert json.loads(found["edge_case-r-over-max-length-001"])["order_id"] == "A1A1A1A1A"
    assert len(found["edge_case-r-long-001"]) == LONG


def test_a_field_gets_a_wrong_type_and_a_null_unless_null_is_allowed() -> None:
    schema = {
        **SCHEMA,
        "properties": {**SCHEMA["properties"], "reason": {"type": ["string", "null"]}},
    }
    found = refund(ORDER, schema)

    assert json.loads(found["edge_case-r-wrong-type-001"])["order_id"] == 12345
    assert json.loads(found["edge_case-r-null-field-001"]) == {"order_id": None, "reason": "broken"}
    assert "edge_case-r-null-field-002" not in found


def test_a_long_first_input_keeps_the_mixed_scripts() -> None:
    found = refund("A" * LONG, None)

    assert found["edge_case-r-mixed-scripts-001"].endswith(MIXED)
    assert len(found["edge_case-r-mixed-scripts-001"]) == LONG


def test_only_variations_the_schema_rejects_are_kept() -> None:
    nullable = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    coded = {"type": "string", "maxLength": 10, "pattern": "^A-[0-9]+$"}
    schema = {"type": "object", "properties": {"a": nullable, "c": coded}}
    found = refund('{"a": "x", "c": "A-1"}', schema)

    assert "edge_case-r-null-field-001" in found
    assert json.loads(found["edge_case-r-null-field-001"]) == {"a": "x", "c": None}
    assert "edge_case-r-null-field-002" not in found
    assert "edge_case-r-at-max-length-001" not in found
    assert "edge_case-r-over-max-length-001" in found


def test_a_schema_ref_outside_the_schema_is_not_followed(tmp_path: Path) -> None:
    other = tmp_path / "order.json"
    other.write_text('{"type": "object"}', encoding="utf-8")

    assert len(refund(ORDER, {"$ref": other.as_uri()})) == 4


def test_without_a_usable_json_input_only_text_edges_are_made() -> None:
    kinds = {"empty", "blank", "long", "mixed-scripts"}
    for first in ("Refund A1.", "[1, 2]", '{"order_id": 7}', "{" * 5000):
        found = refund(first)
        assert {key.split("-", 2)[2].rsplit("-", 1)[0] for key in found} == kinds


def test_an_unusable_schema_is_left_to_the_contract_check() -> None:
    assert len(refund(ORDER, {"type": "nope"})) == 4
    assert len(refund(ORDER, {"$ref": "urn:missing"})) == 4
    assert len(refund(ORDER, {"type": "object", "maxLength": -1})) == 4


def test_edge_cases_belong_to_no_task_and_say_what_to_handle() -> None:
    scenarios = generate(support(), config=EDGES)

    assert all(s.task_id is None and s.category is ScenarioCategory.EDGE_CASE for s in scenarios)
    assert all(s.expected_behavior for s in scenarios)


def test_a_task_without_inputs_has_no_edge_cases() -> None:
    assert edge_cases(contract(tasks=[{"id": "t", "description": "Answer."}])) == []
