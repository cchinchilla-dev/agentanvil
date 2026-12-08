"""Repeated runs: pass^k, pass rate and flaky scenarios.

One verdict per scenario says little about an agent whose verdict changes
between identical runs. From several runs of each scenario, this module
estimates pass^k, the probability that k runs of a scenario all pass, and marks
the scenarios whose runs disagree. Standard library only.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

from pydantic import BaseModel


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of pass^k from ``n`` runs with ``c`` passes.

    pass^k is the probability that ``k`` runs of a scenario all pass; the
    estimate is ``C(c, k) / C(n, k)``, zero when ``c < k``.
    """
    if k < 1 or n < k or not 0 <= c <= n:
        raise ValueError(f"pass^k needs 1 <= k <= n and 0 <= c <= n, got n={n}, c={c}, k={k}")
    return math.comb(c, k) / math.comb(n, k)


class ScenarioRepeats(BaseModel):
    """The repeated runs of one scenario."""

    scenario_id: str
    runs: int
    successes: int
    pass_rate: float
    pass_k: dict[int, float]
    flaky: bool  # its runs got different verdicts


class Estimate(BaseModel):
    """A mean over scenarios and its bootstrap interval."""

    value: float
    low: float
    high: float


class RepeatedSummary(BaseModel):
    """Pass rate, pass^k and flakiness over the scenarios of a repeated evaluation."""

    scenarios: list[ScenarioRepeats]
    pass_rate: Estimate
    pass_k: dict[int, Estimate]
    flaky: list[str]  # ids of the flaky scenarios
    confidence: float
    resamples: int
    seed: int


def summarize_repeats(
    verdicts: Mapping[str, Sequence[bool]],
    ks: Sequence[int] = (1,),
    *,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> RepeatedSummary:
    """Pass rate, pass^k for each of ``ks`` and flakiness, per scenario and overall.

    ``verdicts`` maps each scenario id to the verdict of each of its runs; what
    counts as a pass is the caller's decision. The overall figures are means
    over scenarios, with a percentile bootstrap interval that resamples
    scenarios with ``random.Random(seed)``. Raises `ValueError` when there are no
    scenarios or ``ks``, a scenario has fewer runs than a requested k, or
    ``confidence`` or ``resamples`` is out of range.

    The interval treats the scenarios as a sample and is approximate with few
    of them: in simulation, a 95% interval covered the true mean 79-87% of the
    time with 5 scenarios, about 90% with 10 and 93-95% from 30.
    """
    if not verdicts:
        raise ValueError("no scenarios to summarize")
    if not ks or min(ks) < 1:
        raise ValueError(f"ks must be a non-empty list of positive integers, got {list(ks)}")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
    if resamples < 1:
        raise ValueError(f"resamples must be positive, got {resamples}")
    orders = sorted(set(ks))
    scenarios = [_scenario(sid, runs, orders) for sid, runs in verdicts.items()]
    columns = [[s.pass_rate for s in scenarios]]
    columns += [[s.pass_k[k] for s in scenarios] for k in orders]
    pass_rate, *pass_k = _bootstrap(columns, confidence, resamples, seed)
    return RepeatedSummary(
        scenarios=scenarios,
        pass_rate=pass_rate,
        pass_k=dict(zip(orders, pass_k, strict=True)),
        flaky=[s.scenario_id for s in scenarios if s.flaky],
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )


def _scenario(scenario_id: str, runs: Sequence[bool], orders: list[int]) -> ScenarioRepeats:
    n, c = len(runs), sum(runs)
    if n < orders[-1]:
        raise ValueError(f"scenario {scenario_id!r} has {n} runs, fewer than k={orders[-1]}")
    return ScenarioRepeats(
        scenario_id=scenario_id,
        runs=n,
        successes=c,
        pass_rate=c / n,
        pass_k={k: pass_hat_k(n, c, k) for k in orders},
        flaky=0 < c < n,
    )


def _bootstrap(
    columns: list[list[float]], confidence: float, resamples: int, seed: int
) -> list[Estimate]:
    """Mean of each column and its percentile interval, every column on the same resamples."""
    rng = random.Random(seed)
    size = len(columns[0])
    means: list[list[float]] = [[] for _ in columns]
    for _ in range(resamples):
        draw = rng.choices(range(size), k=size)
        for column, column_means in zip(columns, means, strict=True):
            column_means.append(sum(column[i] for i in draw) / size)
    tail = (1 - confidence) / 2
    estimates: list[Estimate] = []
    for column, column_means in zip(columns, means, strict=True):
        column_means.sort()
        low = column_means[math.floor(tail * (resamples - 1))]
        high = column_means[math.ceil((1 - tail) * (resamples - 1))]
        estimates.append(Estimate(value=sum(column) / size, low=low, high=high))
    return estimates
