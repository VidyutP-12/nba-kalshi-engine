"""Ways to measure how good a set of predictions is."""

from __future__ import annotations

import statistics

import numpy as np


def mean_absolute_error(actual: list[float], predicted: list[float]) -> float:
    """Average size of the miss, ignoring direction. Lower is better."""
    misses = [abs(a - p) for a, p in zip(actual, predicted)]
    return statistics.mean(misses)


def brier_score(probabilities: list[float], outcomes: list[int]) -> float:
    """Average squared gap between the probability and what happened (1 or 0). Lower is better.

    Always saying 50% scores 0.25.
    """
    return statistics.mean((p - o) ** 2 for p, o in zip(probabilities, outcomes))


def calibration_table(
    probabilities: list[float], outcomes: list[int], bins: int = 10
) -> list[tuple[float, float, int]]:
    """Group predictions by size and compare them with reality.

    Returns (average predicted, share that happened, count) for each group that
    has data. In a well-calibrated model the first two numbers match: things it
    calls 70% likely happen about 70% of the time.
    """
    groups: dict[int, list[tuple[float, int]]] = {}
    for p, o in zip(probabilities, outcomes):
        groups.setdefault(min(int(p * bins), bins - 1), []).append((p, o))
    return [
        (statistics.mean(p for p, _ in group), statistics.mean(o for _, o in group), len(group))
        for _, group in sorted(groups.items())
    ]


def bootstrap_by_group(
    values: list[float], groups: list, repeats: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """The average of ``values`` and its 95% range, when values in a group rise and fall together.

    Bets on the same game are not independent: if it is a blowout, many lose
    at once. So we do not redraw single bets. We redraw whole GAMES at random, with
    replacement, compute the average, and repeat 2,000 times. The middle 95%
    of those averages is the range. With one group there is no range to
    estimate, so it returns NaN for both ends.
    """
    _, index = np.unique(np.asarray(groups), return_inverse=True)
    totals, counts = np.bincount(index, weights=np.asarray(values, dtype=float)), np.bincount(index)
    average = float(totals.sum() / counts.sum())
    if len(counts) < 2:
        return average, float("nan"), float("nan")
    picks = np.random.default_rng(seed).integers(0, len(counts), size=(repeats, len(counts)))
    averages = totals[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(averages, [2.5, 97.5])
    return average, float(low), float(high)
