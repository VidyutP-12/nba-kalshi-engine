"""Count distributions: turning an average into probabilities.

Points, rebounds and assists are counts (0, 1, 2, ...). The simplest model
for a count is the Poisson distribution, which needs only the mean. Its big
assumption is that the variance EQUALS the mean, so we check that first.
"""

from __future__ import annotations

import math
import statistics


def poisson_pmf(k: int, mean: float) -> float:
    """P(X = k) for a Poisson distribution: e^(-mean) * mean^k / k!"""
    return math.exp(-mean) * mean**k / math.factorial(k)


def dispersion_index(values: list[int]) -> float:
    """Variance divided by mean: how spread out a count is, compared with Poisson.

        about 1        the spread is what Poisson expects
        well above 1   "overdispersed": big and small games are more common than Poisson says

    Example: [2, 4, 6] has mean 4 and sample variance 4 -> 1.0
    """
    raise NotImplementedError("Exercise 5: use statistics.variance(values) and statistics.mean(values)")
