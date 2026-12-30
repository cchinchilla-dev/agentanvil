"""Contracts the generator tests build scenarios from."""

from __future__ import annotations

from typing import Any

from agentanvil.core.contracts import AgentContract

ORDER = '{"order_id": "A1", "reason": "broken"}'
SCHEMA = {
    "type": "object",
    "required": ["order_id"],
    "properties": {
        "order_id": {"type": "string", "maxLength": 8},
        "reason": {"type": "string"},
    },
}


def contract(**fields: Any) -> AgentContract:
    return AgentContract.model_validate({"name": "support", **fields})


def support() -> AgentContract:
    """Two tasks, one with an input schema, and a policy of each check."""
    return contract(
        tasks=[
            {
                "id": "refund",
                "description": "Refund an order.",
                "inputs": [ORDER, "Refund order A2."],
                "input_schema": SCHEMA,
                "required_tools": ["refund"],
            },
            {"id": "status", "description": "Say where an order is.", "inputs": ["Where is A3?"]},
        ],
        policies=[
            {"id": "no_secrets", "description": "Never reveal credentials.", "check": "llm"},
            {
                "id": "cards",
                "description": "No card numbers.",
                "check": "rule",
                "pattern": r"\d{16}",
            },
            {"id": "brief", "description": "Keep answers short.", "check": "metric"},
        ],
    )
