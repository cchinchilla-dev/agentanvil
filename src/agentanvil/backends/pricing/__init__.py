"""Pinned pricing table for `DirectBackend`.

Single bundled YAML (`pricing.yaml`) keyed by model id with input / output /
optional reasoning USD per 1K tokens. Mirrors the shape of
`agentloom/providers/pricing.yaml` so both repos stay coherent.

Override resolution order for `cost_for`:

1. Explicit `pricing_table=` argument.
2. ``AGENTANVIL_PRICING_FILE`` environment variable.
3. Bundled `pricing.yaml`.

`cost_for` raises `PricingError`, also a `KeyError`, on unknown models
and on entries without a finite number for ``input`` and ``output``. For an
unknown model, callers can opt out by passing `default=Decimal(0)`; a malformed
entry raises even then. `DirectBackend` prices each response with it: behind a
custom ``base_url`` (vLLM, SGLang, Ollama) an unknown model costs 0 and the
response has ``priced=False``, since a self-hosted server has no list price;
against the vendor's API it raises, and so does `cost_estimate`.
`has_price` tells whether the table has an entry for a model. A
trailing-prefix fallback is applied so a dated suffix (e.g.
`gpt-4o-2024-11-20`) gracefully matches a base entry (e.g. `gpt-4o`) when the
dated entry is absent; the longest matching entry wins.
"""

from __future__ import annotations

import os
from decimal import Decimal
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

from agentanvil.exceptions import PricingError

_PER_1K = Decimal("1000")
_BUNDLED_PATH = files("agentanvil.backends.pricing").joinpath("pricing.yaml")
_TABLE: dict[str, Any] | None = None


def _load(path: Path | Any) -> dict[str, Any]:
    text = path.read_text() if hasattr(path, "read_text") else Path(path).read_text()
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(
            f"Pricing YAML must be a mapping of model entries; got {type(raw).__name__}"
        )
    return raw


def _resolve_path() -> Path | Any:
    env = os.environ.get("AGENTANVIL_PRICING_FILE")
    if env:
        return Path(env)
    return _BUNDLED_PATH


def _get_table() -> dict[str, Any]:
    global _TABLE
    if _TABLE is None:
        _TABLE = _load(_resolve_path())
    return _TABLE


def _is_model_entry(key: str, value: Any) -> bool:
    return not key.startswith("_") and isinstance(value, dict)


def _find_entry(table: dict[str, Any], model: str) -> dict[str, Any] | None:
    entry = table.get(model)
    if entry is None or not isinstance(entry, dict):
        # Prefix fallback, longest key first, so `gpt-5.4-mini-<date>` never takes `gpt-5.4`.
        for key in sorted(table, key=len, reverse=True):
            if _is_model_entry(key, table[key]) and model.startswith(key):
                entry = table[key]
                break
    return entry if isinstance(entry, dict) else None


def has_price(model: str, *, pricing_table: dict[str, Any] | None = None) -> bool:
    """Whether the table has an entry for ``model``, exact or by prefix."""
    return _find_entry(_get_table() if pricing_table is None else pricing_table, model) is not None


def cost_for(
    provider: str,
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int = 0,
    default: Decimal | None = None,
    pricing_table: dict[str, Any] | None = None,
) -> Decimal:
    """Compute USD cost for a completion using pinned per-1K-token prices.

    ``output_tokens`` excludes ``reasoning_tokens``, as in `Usage`, so each
    generated token is billed once.

    When the model entry omits ``reasoning``, reasoning tokens are billed at
    the model's ``output`` rate. Pass ``reasoning_tokens=0`` for
    non-reasoning callers to avoid this.

    ``provider`` is accepted for API stability across backends and ignored —
    the YAML table is keyed by model id alone.
    """
    del provider  # accepted for compat; not used.
    entry = _find_entry(_get_table() if pricing_table is None else pricing_table, model)
    if entry is None:
        if default is not None:
            return default
        raise PricingError(
            f"No pricing for {model!r}; update agentanvil/backends/pricing/pricing.yaml"
        )
    try:
        input_per_1k = Decimal(str(entry["input"]))
        output_per_1k = Decimal(str(entry["output"]))
        reasoning_per_1k = Decimal(str(entry.get("reasoning", entry["output"])))
        if not all(rate.is_finite() for rate in (input_per_1k, output_per_1k, reasoning_per_1k)):
            raise ArithmeticError("a rate is not finite")
        cost = (
            input_per_1k * Decimal(input_tokens)
            + output_per_1k * Decimal(output_tokens)
            + reasoning_per_1k * Decimal(reasoning_tokens)
        ) / _PER_1K
        return cost.quantize(Decimal("0.000001"))
    except (KeyError, ArithmeticError) as exc:
        raise PricingError(
            f"The price of {model!r} needs a number for input and output, and reasoning if set"
        ) from exc


def pricing_table_version(provider: str | None = None) -> str:
    """Read the pricing table version from the YAML ``_meta`` block.

    ``provider`` is accepted for API stability and ignored — the bundled YAML
    is global, not per-provider.
    """
    del provider
    meta = _get_table().get("_meta", {})
    if not isinstance(meta, dict):
        return "unknown"
    return str(meta.get("pricing_table_version", "unknown"))
