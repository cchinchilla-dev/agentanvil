"""Exception hierarchy for AgentAnvil.

Mirrors the shape of `agentloom.exceptions` so consumers can write a single
``except AgentAnvilError`` clause to catch any framework error. Concrete
subclasses are domain-scoped: backends, runner, record/replay, contract, analyzer.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentanvil.backends.types import LLMResponse


class AgentAnvilError(Exception):
    """Base class for every AgentAnvil exception."""


class BackendError(AgentAnvilError):
    """Raised when an `LLMBackend` cannot fulfil a request.

    Used for misconfiguration (unknown provider, missing credentials) and
    transport-level failures the backend cannot recover from.
    """


class PricingError(BackendError, KeyError):
    """Raised when the pricing table has no usable price for a model.

    Also a `KeyError`, which is what a missing or malformed price raised before this class existed.
    """

    def __str__(self) -> str:
        # `KeyError.__str__` would wrap the message in quotes.
        return Exception.__str__(self)


class BudgetExceededError(BackendError):
    """Raised when a backend has spent its ``max_cost_usd``.

    ``response`` is the answer whose cost crossed the limit, so a caller can
    keep it as a partial result; a call refused because the budget was already
    spent has none.
    """

    def __init__(
        self, limit_usd: Decimal, spent_usd: Decimal, response: LLMResponse | None = None
    ) -> None:
        self.limit_usd = limit_usd
        self.spent_usd = spent_usd
        self.response = response
        super().__init__(f"Budget exceeded: spent ${spent_usd:.4f} of ${limit_usd:.4f}")


class RunnerError(AgentAnvilError):
    """Raised when a `Runner` cannot execute a scenario."""


class ImageDigestMismatchError(RunnerError):
    """Raised when a container image is not the one a run expects, compared by its id."""

    def __init__(self, expected: str, actual: str) -> None:
        super().__init__(f"image digest drift: expected {expected}, got {actual}")
        self.expected = expected
        self.actual = actual


class RecordingError(AgentAnvilError):
    """Raised when the record/replay envelope is malformed or unreadable.

    Examples: schema-version mismatch, corrupt JSON, missing keys.
    """


class ReplayMissError(RecordingError, KeyError):
    """Raised when a replay has no recorded response left for a call.

    Also a `KeyError`, which is what replay misses raised before this class existed.
    """

    def __str__(self) -> str:
        # `KeyError.__str__` would wrap the message in quotes.
        return Exception.__str__(self)


class ReplayDivergenceError(RecordingError):
    """Raised when a crossing differs from its reference and the session aborts on divergence."""


class ContractValidationError(AgentAnvilError):
    """Raised when an `AgentContract` fails validation."""


class AnalyzerError(AgentAnvilError):
    """Raised when the analyzer cannot read an agent, such as a path that does not exist."""
