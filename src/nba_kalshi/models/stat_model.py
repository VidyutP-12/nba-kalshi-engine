"""Predict one stat for one game, as a full probability distribution.

Two steps:
    1. A linear regression predicts the MEAN (e.g. 24.3 points).
    2. A negative binomial around that mean gives P(stat >= k) for any k.

The spread comes from how far training games landed from their predicted means.
We fit a straight line, variance = a + b * mean, and then turn the variance into
the negative binomial's r with r = mean^2 / (variance - mean). So r differs
from player to player. A single r for everyone would make the variance grow with
the SQUARE of the mean, which is far too much spread for stars.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nba_kalshi.models.distributions import prob_at_least

MIN_MEAN = 0.25  # a regression can go below zero; a count's mean cannot


def feature_columns(stat: str) -> list[str]:
    """Inputs known before the game. ``extra_missing_*`` is, if it was built from the injury report."""
    allows = [] if stat == "pts" else [f"opp_allows_{stat}"]  # for points, opp_def already says it
    return [
        f"{stat}_season", f"{stat}_decay", "minutes_season", "minutes_decay",
        "opp_def", "team_pace", "opp_pace", f"extra_missing_{stat}",
        "fga_decay", "fta_decay", "minutes_last1", "minutes_last3", f"{stat}_last_season_pull", *allows,
    ]


@dataclass(frozen=True)
class StatModel:
    stat: str
    columns: tuple[str, ...]
    coefficients: np.ndarray
    variance_line: tuple[float, float]  # (a, b) in variance = a + b * mean

    @classmethod
    def fit(cls, stat: str, train: pd.DataFrame, columns: list[str] | None = None) -> StatModel:
        columns = columns or feature_columns(stat)
        train = train.dropna(subset=columns)
        actual = train[stat].to_numpy(dtype=float)
        coefficients, *_ = np.linalg.lstsq(_matrix(train, columns), actual, rcond=None)
        mean = np.maximum(_matrix(train, columns) @ coefficients, MIN_MEAN)
        # Squared misses are much noisier for high means, so weight them down.
        weight = 1 / np.maximum(mean, 1)
        line = np.column_stack([np.ones(len(mean)), mean])
        (a, b), *_ = np.linalg.lstsq(line * weight[:, None], (actual - mean) ** 2 * weight, rcond=None)
        return cls(stat, tuple(columns), coefficients, (float(a), float(b)))

    def predict_mean(self, table: pd.DataFrame) -> np.ndarray:
        return np.maximum(_matrix(table, list(self.columns)) @ self.coefficients, MIN_MEAN)

    def prob_at_least(self, k: int, mean: float) -> float:
        return prob_at_least(k, mean, self.r_at(mean))

    def r_at(self, mean: float) -> float | None:
        """The negative binomial's r for this mean. None means no extra spread: plain Poisson."""
        a, b = self.variance_line
        extra = a + b * mean - mean  # variance beyond Poisson
        return mean**2 / extra if extra > 0 else None


def _matrix(table: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return np.column_stack([np.ones(len(table)), table[columns].to_numpy(dtype=float)])
