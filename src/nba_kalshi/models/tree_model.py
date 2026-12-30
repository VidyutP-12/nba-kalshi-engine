"""Our linear model plus LightGBM, a machine-learning model made of decision trees.

A decision tree asks yes/no questions ("over 30 minutes a game?", "is a big
scorer out?") and gives an answer at the end of each path. LightGBM builds many small
trees in a row, and each new one tries to fix the mistakes left by the ones before.

The linear model makes the first guess here, and the trees only learn what it
gets wrong. That needs far less data than learning everything from scratch.

LightGBM is optional: python -m pip install -r requirements-ml.txt
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from nba_kalshi.features.builder import STATS
from nba_kalshi.models.stat_model import MIN_MEAN, StatModel

# Chosen on 2025-26 games only. Small, slow-learning trees, because game results are mostly luck.
PARAMS = {
    "objective": "regression", "num_leaves": 4, "min_data_in_leaf": 200, "learning_rate": 0.03,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.5, "seed": 0, "verbosity": -1,
}
TREES = 100


def tree_columns() -> list[str]:
    """Trees can choose for themselves, so they get every feature we have."""
    averages = [
        f"{stat}_{kind}" for stat in (*STATS, "minutes") for kind in ("season", "last5", "last10", "last20", "decay")
    ]
    return [
        *averages, *(f"{stat}_per_min" for stat in STATS),
        *(f"{kind}_{stat}" if kind == "opp_allows" else f"{stat}_{kind}"
          for kind in ("last_season_pull", "opp_allows") for stat in STATS),
        "fga_decay", "fta_decay", "minutes_last1", "minutes_last3",
        "games_before", "rest_days", "back_to_back", "is_home", "team_pace", "opp_pace", "opp_def",
        *(f"{kind}_{stat}" for kind in ("missing", "extra_missing") for stat in STATS),
    ]


@dataclass(frozen=True)
class TreeStatModel:
    """Same methods as StatModel, so either can be used in its place."""

    base: StatModel
    trees: Any

    @classmethod
    def fit(cls, stat: str, train: pd.DataFrame) -> TreeStatModel:
        import lightgbm

        base = StatModel.fit(stat, train)
        train = train.dropna(subset=list(base.columns))
        left_over = train[stat].to_numpy(dtype=float) - base.predict_mean(train)
        data = lightgbm.Dataset(train[tree_columns()], left_over)
        return cls(base, lightgbm.train(PARAMS, data, TREES))

    def predict_mean(self, table: pd.DataFrame) -> np.ndarray:
        return np.maximum(self.base.predict_mean(table) + self.trees.predict(table[tree_columns()]), MIN_MEAN)

    def prob_at_least(self, k: int, mean: float) -> float:
        return self.base.prob_at_least(k, mean)
