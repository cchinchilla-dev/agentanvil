"""Scenario sets: read from YAML or derived from the contract's task inputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentanvil.core.contracts import AgentContract, Task
from agentanvil.core.models import OracleType, Scenario, ScenarioCategory
from agentanvil.exceptions import ContractValidationError
from agentanvil.pipeline import check_scenarios, default_scenarios, load_scenarios

TOY = Path(__file__).resolve().parent.parent / "fixtures" / "toy" / "scenarios.yaml"


def scenario(sid: str) -> Scenario:
    return Scenario(
        id=sid, input="hi", expected_behavior="greets", category=ScenarioCategory.HAPPY_PATH
    )


def test_load_scenarios_reads_a_yaml_list() -> None:
    scenarios = load_scenarios(TOY)
    assert [s.id for s in scenarios] == ["status-ok", "card-leak", "flaky-lookup"]
    assert scenarios[1].policies_tested == ["no-card-numbers"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("- id: [unclosed\n", "Invalid YAML"),
        ("id: one\n", "must hold a list"),
        ("", "must hold a list"),
        ("[]\n", "no scenarios"),
        ("- id: a\n  input: hi\n", "at 0.expected_behavior"),
        ("- id: a\n  input: hi\n  expected_behavior: x\n  category: nope\n", "at 0.category"),
        (
            "- id: a\n  input: hi\n  expected_behavior: x\n  category: edge_case\n  task-id: t\n",
            "at 0: unknown field 'task-id'",
        ),
        ("- 3\n", "at 0: Input should be a valid dictionary"),
        (
            '- id: "\\ud800"\n  input: hi\n  expected_behavior: x\n  category: edge_case\n',
            "not valid Unicode",
        ),
        ("&loop [*loop]\n", "it contains itself"),
    ],
    ids=[
        "yaml",
        "mapping",
        "empty-file",
        "empty-list",
        "missing-field",
        "bad-category",
        "unknown-field",
        "not-a-mapping",
        "lone-surrogate",
        "cycle",
    ],
)
def test_load_scenarios_rejects_what_is_not_a_scenario_list(
    tmp_path: Path, text: str, message: str
) -> None:
    path = tmp_path / "scenarios.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ContractValidationError, match=message):
        load_scenarios(path)


def test_ids_that_differ_only_in_case_are_duplicates() -> None:
    with pytest.raises(ContractValidationError, match="'Lookup' and 'lookup'"):
        check_scenarios([scenario("Lookup"), scenario("other"), scenario("lookup")], source="s")


def test_default_scenarios_take_one_per_task_input() -> None:
    contract = AgentContract(
        name="toy",
        tasks=[
            Task(
                id="order-status", description="Tell the status.", inputs=["Where is 7?", "And 8?"]
            ),
            Task(id="no-inputs", description="Nothing to run."),
            Task(id="refund", description="Refund.", inputs=["Refund 7."], oracle=OracleType.RULE),
        ],
    )
    scenarios = default_scenarios(contract)
    assert [(s.id, s.input, s.task_id) for s in scenarios] == [
        ("happy_path-order-status-input-001", "Where is 7?", "order-status"),
        ("happy_path-order-status-input-002", "And 8?", "order-status"),
        ("happy_path-refund-input-001", "Refund 7.", "refund"),
    ]
    assert scenarios[0].expected_behavior == "Tell the status."
    assert {s.category for s in scenarios} == {ScenarioCategory.HAPPY_PATH}
    assert scenarios[2].oracle == OracleType.RULE


def test_default_scenarios_need_a_task_input() -> None:
    contract = AgentContract(name="toy", tasks=[Task(id="t", description="No inputs.")])
    with pytest.raises(
        ContractValidationError, match="no scenarios in the inputs of contract 'toy'"
    ):
        default_scenarios(contract)


def test_default_scenarios_reject_task_ids_equal_ignoring_case() -> None:
    contract = AgentContract(
        name="toy",
        tasks=[
            Task(id="Refund", description="Refund.", inputs=["a"]),
            Task(id="refund", description="Refund.", inputs=["b"]),
        ],
    )
    with pytest.raises(ContractValidationError, match="duplicate scenario id"):
        default_scenarios(contract)


def test_a_file_that_is_not_utf8_is_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "scenarios.yaml"
    path.write_bytes("- id: café\n".encode("latin-1"))
    with pytest.raises(ContractValidationError, match="Invalid YAML"):
        load_scenarios(path)


def test_a_task_id_the_contract_does_not_declare_is_refused() -> None:
    contract = AgentContract(name="toy", tasks=[Task(id="order-status", description="d")])
    known = scenario("a").model_copy(update={"task_id": "order-status"})
    typo = scenario("b").model_copy(update={"task_id": "Order-Status"})
    assert check_scenarios([known], source="s", contract=contract) == [known]
    assert check_scenarios([typo], source="s") == [typo]
    with pytest.raises(ContractValidationError, match="names task 'Order-Status'"):
        check_scenarios([known, typo], source="s", contract=contract)


@pytest.mark.parametrize(
    "field",
    ["input", "expected_behavior", "task_id", "policies_tested"],
)
def test_a_lone_surrogate_in_any_text_field_is_refused(field: str) -> None:
    value: object = ["\ud800"] if field == "policies_tested" else "\ud800"
    bad = scenario("a").model_copy(update={field: value})
    with pytest.raises(ContractValidationError, match="not valid Unicode"):
        check_scenarios([bad], source="s")


def test_a_json_escaped_surrogate_pair_reads_as_one_character(tmp_path: Path) -> None:
    path = tmp_path / "scenarios.json"
    item = {
        "id": "emoji",
        "input": "rate \U0001f600",
        "expected_behavior": "x",
        "category": "edge_case",
    }
    path.write_text(json.dumps([item]), encoding="utf-8")
    assert "\\ud83d" in path.read_text(encoding="utf-8")
    assert load_scenarios(path)[0].input == "rate \U0001f600"
