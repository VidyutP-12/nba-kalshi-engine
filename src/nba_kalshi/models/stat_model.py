"""Predict one stat for one game, as a full probability distribution.

Two steps:
    1. A linear regression predicts the MEAN (e.g. 24.3 points).
    2. A negative binomial around that mean gives P(stat >= k) for any k.

The spread ``r`` is estimated from how far training games landed from their
predicted means. From variance = mean + mean^2 / r, solving for r gives
r = mean^2 / (variance - mean). We do that over all training games at once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nba_kalshi.models.distributions import prob_at_least

MIN_MEAN = 0.25  # a regression can go below zero; a count's mean cannot


def feature_columns(stat: str) -> list[str]:
    """Inputs known the morning of the game. ``missing_*`` is left out until we have injury reports."""
    return [
        f"{stat}_season", f"{stat}_decay", "minutes_season", "minutes_decay",
        "opp_def", "team_pace", "opp_pace",
    ]


@dataclass(frozen=True)
class StatModel:
    stat: str
    columns: tuple[str, ...]
    coefficients: np.ndarray
    r: float | None  # None means "no extra spread": plain Poisson

    @classmethod
    def fit(cls, stat: str, train: pd.DataFrame, columns: list[str] | None = None) -> StatModel:
        columns = columns or feature_columns(stat)
        train = train.dropna(subset=columns)
        actual = train[stat].to_numpy(dtype=float)
        coefficients, *_ = np.linalg.lstsq(_matrix(train, columns), actual, rcond=None)
        mean = np.maximum(_matrix(train, columns) @ coefficients, MIN_MEAN)
        extra = ((actual - mean) ** 2 - mean).sum()  # variance beyond Poisson
        r = float((mean**2).sum() / extra) if extra > 0 else None
        return cls(stat, tuple(columns), coefficients, r)

    def predict_mean(self, table: pd.DataFrame) -> np.ndarray:
        return np.maximum(_matrix(table, list(self.columns)) @ self.coefficients, MIN_MEAN)

    def prob_at_least(self, k: int, mean: float) -> float:
        return prob_at_least(k, mean, self.r)


def _matrix(table: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return np.column_stack([np.ones(len(table)), table[columns].to_numpy(dtype=float)])
