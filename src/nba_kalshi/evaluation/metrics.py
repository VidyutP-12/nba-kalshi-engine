"""Ways to measure how good a set of predictions is."""

from __future__ import annotations

import statistics


def mean_absolute_error(actual: list[float], predicted: list[float]) -> float:
    """Average size of the miss, ignoring direction. Lower is better."""
    misses = [abs(a - p) for a, p in zip(actual, predicted)]
    return statistics.mean(misses)