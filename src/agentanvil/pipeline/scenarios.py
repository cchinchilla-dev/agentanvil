"""The scenarios of a suite: read from a YAML file, or one per input of the contract's tasks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import yaml
from pydantic import TypeAdapter, ValidationError

from agentanvil.core.contracts import AgentContract
from agentanvil.core.models import Scenario, ScenarioCategory
from agentanvil.exceptions import ContractValidationError

_SCENARIO_LIST = TypeAdapter(list[Scenario])


def load_scenarios(path: str | Path) -> list[Scenario]:
    """Read a YAML file that holds a list of scenarios.

    Raises `ContractValidationError` when the file is not valid YAML or contains
    itself through an alias, it is not a list of valid scenarios, a scenario has
    a field `Scenario` does not define, or `check_scenarios` refuses the list.
    """
    try:
        data = _joined(yaml.safe_load(Path(path).read_bytes()))
    except yaml.YAMLError as exc:
        raise ContractValidationError(f"Invalid YAML in {path}: {exc}") from exc
    except RecursionError as exc:
        message = f"Invalid YAML in {path}: it contains itself or is nested too deeply"
        raise ContractValidationError(message) from exc
    if not isinstance(data, list):
        raise ContractValidationError(f"{path} must hold a list of scenarios")
    for n, item in enumerate(data):
        fields = item if isinstance(item, dict) else {}
        unknown = [str(key) for key in fields if key not in Scenario.model_fields]
        if unknown:
            message = f"Invalid scenario in {path} at {n}: unknown field {unknown[0]!r}"
            raise ContractValidationError(message)
    try:
        scenarios = _SCENARIO_LIST.validate_python(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        message = f"Invalid scenario in {path} at {where}: {first['msg']}"
        raise ContractValidationError(message) from exc
    return check_scenarios(scenarios, source=str(path))


def default_scenarios(contract: AgentContract) -> list[Scenario]:
    """One happy-path scenario per input of each task, expected to do what the task describes.

    Ids read ``happy_path-<task id>-input-<n>``, with ``n`` from ``001``. Raises
    `ContractValidationError` when no task lists inputs or two ids are equal
    ignoring case.
    """
    category = ScenarioCategory.HAPPY_PATH
    scenarios = [
        Scenario(
            id=f"{category.value}-{task.id}-input-{n:03d}",
            input=text,
            expected_behavior=task.description,
            category=category,
            oracle=task.oracle,
            task_id=task.id,
        )
        for task in contract.tasks
        for n, text in enumerate(task.inputs, start=1)
    ]
    return check_scenarios(
        scenarios, source=f"the inputs of contract {contract.name!r}", contract=contract
    )


def check_scenarios(
    scenarios: Sequence[Scenario], *, source: str, contract: AgentContract | None = None
) -> list[Scenario]:
    """The scenarios as a list, or `ContractValidationError` when they cannot run.

    There must be at least one scenario, its text must be valid Unicode (no
    lone surrogate) and no two ids may be equal ignoring case: ids name files
    on case-insensitive file systems, so ``Lookup`` and ``lookup`` count as
    the same id. With ``contract``, a scenario's ``task_id`` must name one of
    its tasks.
    """
    if not scenarios:
        raise ContractValidationError(f"no scenarios in {source}")
    tasks = None if contract is None else {task.id for task in contract.tasks}
    seen: dict[str, str] = {}
    for scenario in scenarios:
        texts = [scenario.id, scenario.input, scenario.expected_behavior, scenario.task_id or ""]
        if not all(_encodable(text) for text in [*texts, *scenario.policies_tested]):
            raise ContractValidationError(
                f"scenario {scenario.id!r} in {source} holds text that is not valid Unicode"
            )
        if tasks is not None and scenario.task_id is not None and scenario.task_id not in tasks:
            raise ContractValidationError(
                f"scenario {scenario.id!r} in {source} names task {scenario.task_id!r},"
                " which the contract does not declare"
            )
        key = scenario.id.casefold()
        if key in seen:
            raise ContractValidationError(
                f"duplicate scenario id in {source}: {seen[key]!r} and {scenario.id!r}"
            )
        seen[key] = scenario.id
    return list(scenarios)


def _joined(node: object) -> object:
    """``node`` with each surrogate pair in its strings joined into one character.

    YAML keeps a JSON escape such as ``"\\ud83d\\ude00"`` as two surrogates;
    joined, it is the emoji it encodes, and only a lone surrogate is left.
    """
    if isinstance(node, str):
        return node.encode("utf-16", "surrogatepass").decode("utf-16", "surrogatepass")
    if isinstance(node, list):
        return [_joined(item) for item in node]
    if isinstance(node, dict):
        return {_joined(key): _joined(value) for key, value in node.items()}
    return node


def _encodable(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True
