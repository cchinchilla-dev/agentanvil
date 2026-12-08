"""pass^k, pass rate, flaky scenarios and the bootstrap over repeated runs."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from typing import Any

import pytest

from agentanvil.evaluator import pass_hat_k, summarize_repeats

MIXED = {
    "a": [True, True, True, True],
    "b": [True, False, True, True],
    "c": [False, False, True, False],
    "d": [True, True, False, True],
    "e": [False, False, False, False],
}


def test_pass_hat_k_matches_exhaustive_enumeration() -> None:
    for n in range(1, 7):
        for c in range(n + 1):
            runs = [True] * c + [False] * (n - c)
            for k in range(1, n + 1):
                subsets = list(combinations(runs, k))
                exact = Fraction(sum(all(s) for s in subsets), len(subsets))
                assert pass_hat_k(n, c, k) == pytest.approx(float(exact))


def test_pass_hat_k_is_zero_when_k_exceeds_successes() -> None:
    assert pass_hat_k(5, 2, 3) == 0.0
    assert pass_hat_k(5, 0, 1) == 0.0


def test_unanimous_runs_are_not_flaky() -> None:
    summary = summarize_repeats({"pass": [True] * 3, "fail": [False] * 3, "once": [True]})
    assert summary.flaky == []
    assert [s.flaky for s in summary.scenarios] == [False, False, False]


def test_mixed_verdicts_mark_the_scenario_flaky() -> None:
    summary = summarize_repeats(MIXED, ks=(1, 2))
    assert summary.flaky == ["b", "c", "d"]
    b = summary.scenarios[1]
    assert (b.runs, b.successes, b.pass_rate, b.flaky) == (4, 3, 0.75, True)
    assert b.pass_k == {1: 0.75, 2: 0.5}


def test_bootstrap_is_reproducible_with_seed() -> None:
    first = summarize_repeats(MIXED, ks=(1, 2, 4), resamples=500, seed=7)
    again = summarize_repeats(MIXED, ks=(1, 2, 4), resamples=500, seed=7)
    assert first == again
    assert first.pass_rate.value == pytest.approx(sum(s.pass_rate for s in first.scenarios) / 5)
    for estimate in (first.pass_rate, *first.pass_k.values()):
        assert estimate.low <= estimate.value <= estimate.high


@pytest.mark.parametrize(("n", "c", "k"), [(3, 1, 0), (2, 1, 3), (3, 4, 1), (3, -1, 1)])
def test_pass_hat_k_rejects_invalid_arguments(n: int, c: int, k: int) -> None:
    with pytest.raises(ValueError, match=r"pass\^k needs"):
        pass_hat_k(n, c, k)


@pytest.mark.parametrize(
    ("verdicts", "options", "match"),
    [
        ({}, {}, "no scenarios"),
        (MIXED, {"ks": ()}, "ks must be"),
        (MIXED, {"ks": (0, 1)}, "ks must be"),
        ({"a": [True]}, {"ks": (2,)}, "'a' has 1 runs, fewer than k=2"),
        ({"a": []}, {}, "'a' has 0 runs"),
        (MIXED, {"confidence": 1.0}, "confidence"),
        (MIXED, {"resamples": 0}, "resamples"),
    ],
)
def test_summarize_repeats_rejects_invalid_input(
    verdicts: dict[str, list[bool]], options: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        summarize_repeats(verdicts, **options)
