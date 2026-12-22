"""Comparing a report with its golden, leaving out what changes between identical runs.

Every report compared byte for byte (the dump of a `SuiteResult`, the JSON
report) goes through `normalise_report` and is written with `golden_text` to
``GOLDEN``, relative to the root of its example.
"""

from __future__ import annotations

import json

from agentanvil.record_replay.normalize import JSON, JSONObject

GOLDEN = "expected/report.json"

# When and where a run happened, and every duration, latency and cost.
VOLATILE_SUFFIXES = frozenset(
    {
        "metadata.timestamp_iso",
        "metadata.agentanvil_version",
        "metadata.python_version",
        "metadata.platform",
        "duration_ms",
        "latency_ms",
        "cost_usd",
    }
)


def _parts(path: str) -> tuple[str, ...]:
    """``steps[].duration_ms`` -> ("steps", "[]", "duration_ms")."""
    return tuple(
        part
        for segment in path.split(".")
        for part in ((segment[:-2], "[]") if segment.endswith("[]") else (segment,))
    )


# Constraint findings whose message quotes the measured latency or cost.
_FINDING = ("constraint_compliance", "findings", "[]")
_MEASURED = ("max_latency_ms", "max_cost_per_interaction_usd")

_SUFFIXES = tuple(_parts(suffix) for suffix in sorted(VOLATILE_SUFFIXES))


def normalise_report(report: JSONObject) -> JSONObject:
    """Copy of ``report`` without every field whose path ends in a volatile suffix.

    A path joins keys with ``.`` and marks each list element with ``[]``. The
    suffix matches under any prefix: ``runs[].record.metadata.platform`` ends in
    ``metadata.platform`` and goes, while ``constraints.max_latency_ms`` stays,
    since its last key is not ``latency_ms``. A latency or cost finding also
    loses its message, which quotes the measured value; its ``ref`` stays.
    """
    return _object(report, ())


def golden_text(report: JSONObject) -> str:
    """The normalised report as its golden holds it: indented JSON, sorted keys, a final newline."""
    return json.dumps(normalise_report(report), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _object(node: JSONObject, path: tuple[str, ...]) -> JSONObject:
    out: JSONObject = {}
    measured = path[-len(_FINDING) :] == _FINDING and node.get("ref") in _MEASURED
    for key, value in node.items():
        here = (*path, key)
        if measured and key == "message":
            continue
        if not any(here[-len(suffix) :] == suffix for suffix in _SUFFIXES):
            out[key] = _value(value, here)
    return out


def _value(node: JSON, path: tuple[str, ...]) -> JSON:
    if isinstance(node, dict):
        return _object(node, path)
    if isinstance(node, list):
        return [_value(item, (*path, "[]")) for item in node]
    return node
