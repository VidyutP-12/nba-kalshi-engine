"""Ways to measure how good a set of predictions is."""

from __future__ import annotations

import statistics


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
