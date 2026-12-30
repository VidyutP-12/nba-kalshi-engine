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
    return statistics.variance(values) / statistics.mean(values)



def negative_binomial_pmf(k: int, mean: float, r: float) -> float:
    """P(X = k) for a negative binomial with variance = mean + mean^2 / r.

    A small r means a wide spread. As r grows it turns into the Poisson.
    Worked out with logarithms (lgamma) because the factorials get huge.
    """
    log_p = (
        math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1)
        + r * math.log(r / (r + mean))
        + k * math.log(mean / (r + mean))
    )
    return math.exp(log_p)


def prob_at_least(k: int, mean: float, r: float | None = None) -> float:
    """P(X >= k): the question every Kalshi prop asks. Uses Poisson when r is None."""
    if r is None:
        below = sum(poisson_pmf(i, mean) for i in range(k))
    else:
        below = sum(negative_binomial_pmf(i, mean, r) for i in range(k))
    return min(1.0, max(0.0, 1.0 - below))
