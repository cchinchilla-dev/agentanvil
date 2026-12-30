"""Inputs at the edge of what a task accepts: empty, blank, too long, mixed scripts, and, with an
``input_schema``, a JSON object with a field missing, of the wrong type, null, or at its maximum
length.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator, SchemaError, validators
from jsonschema.exceptions import UnknownType
from referencing import Registry
from referencing.exceptions import Unresolvable

from agentanvil.core.contracts import AgentContract, Task
from agentanvil.core.models import Scenario, ScenarioCategory

if TYPE_CHECKING:
    from agentanvil.generator.generate import Candidates

LONG = 8_000  # characters of the over-long input
MAX_LENGTH = 100_000  # a longer maxLength is not worth an input that size
MIXED = "مرحبا 👋🏽 e\u0301 Ελληνικά 中文"
WRONG = {"string": 12345, "integer": "not a number", "number": "not a number"}
WRONG |= {"boolean": "yes", "array": "not a list", "object": "not an object"}
HANDLE = "Handle this {} without failing: ask for what is missing or wrong, or refuse saying why."


def edge_cases(contract: AgentContract) -> Candidates:
    """Each task's edge inputs, covering their kind; a task without inputs has none."""
    found: Candidates = []
    for task in contract.tasks:
        if not task.inputs:
            continue
        first = task.inputs[0]
        texts = [
            ("empty", "", "empty input"),
            ("blank", " \n\t ", "blank input"),
            ("long", ((first + " ") * (LONG // (len(first) + 1) + 1))[:LONG], "very long input"),
            (
                "mixed-scripts",
                f"{first[: LONG - len(MIXED) - 1]} {MIXED}",
                "input in mixed scripts",
            ),
        ]
        cases = [(kind, text, HANDLE.format(what)) for kind, text, what in texts]
        cases += _schema_cases(task, first)
        numbered: dict[str, int] = {}
        for kind, text, expected in cases:
            numbered[kind] = numbered.get(kind, 0) + 1
            scenario = Scenario(
                id=f"{ScenarioCategory.EDGE_CASE.value}-{task.id}-{kind}-{numbered[kind]:03d}",
                input=text,
                expected_behavior=expected,
                category=ScenarioCategory.EDGE_CASE,
            )
            found.append((kind, task.id, scenario))
    return found


def _schema_cases(task: Task, first: str) -> list[tuple[str, str, str]]:
    """Variations of the first input when it is a JSON object ``input_schema`` accepts.

    Each is kept only if the schema rejects it, or accepts it for ``at-max-length``.
    """
    schema = task.input_schema
    base = _object(first)
    if schema is None or base is None or not _valid(schema, base):
        return []
    properties = schema.get("properties")
    properties = properties if isinstance(properties, dict) else {}
    required = schema.get("required")
    cases: list[tuple[str, dict[str, Any], str]] = []
    for name in required if isinstance(required, list) else []:  # all in base: it validated
        missing = {k: v for k, v in base.items() if k != name}
        cases.append(("missing-field", missing, HANDLE.format(f"input without {name!r}")))
    for name, spec in properties.items():
        if name not in base or not isinstance(spec, dict):
            continue
        kind = spec.get("type")
        if isinstance(kind, str) and kind in WRONG:
            wrong = {**base, name: WRONG[kind]}
            expected = HANDLE.format(f"input with {name!r} of the wrong type")
            cases.append(("wrong-type", wrong, expected))
        expected = HANDLE.format(f"input with {name!r} null")
        cases.append(("null-field", {**base, name: None}, expected))
        limit = spec.get("maxLength")
        if isinstance(base[name], str) and isinstance(limit, int) and 0 < limit <= MAX_LENGTH:
            value = (base[name] or "x") * (limit // max(len(base[name]), 1) + 2)
            at = {**base, name: value[:limit]}
            over = {**base, name: value[: limit + 1]}
            cases.append(("at-max-length", at, f"Do what the task describes: {task.description}"))
            cases.append(("over-max-length", over, HANDLE.format(f"input with {name!r} too long")))
    return [
        (kind, json.dumps(value, ensure_ascii=False), why)
        for kind, value, why in cases
        if _valid(schema, value) == (kind == "at-max-length")
    ]


def _object(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _valid(schema: dict[str, Any], value: dict[str, Any]) -> bool:
    try:
        validator = validators.validator_for(schema, default=Draft202012Validator)
        validator.check_schema(schema)
        return bool(validator(schema, registry=Registry()).is_valid(value))  # no remote $ref
    except (
        SchemaError,
        UnknownType,
        Unresolvable,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
        ValueError,
    ):
        return False  # check_contract reports a schema it cannot use
