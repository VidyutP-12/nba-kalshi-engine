"""Tests for the optional LightGBM model, and for how much history we train on."""

import numpy as np
import pandas as pd
import pytest

from nba_kalshi.forecasting import training_rows
from nba_kalshi.models.stat_model import feature_columns
from nba_kalshi.models.tree_model import TreeStatModel, tree_columns


def test_training_rows_uses_past_games_from_the_last_two_seasons():
    table = pd.DataFrame(dict(season=["2024-25", "2025-26", "2026-27", "2026-27"], games_before=20, minutes_season=30.0,
                              game_date=["2025-01-01", "2026-01-01", "2026-12-01", "2026-12-20"]))
    assert training_rows(table, "2026-12-14")["game_date"].tolist() == ["2026-01-01", "2026-12-01"]
    assert len(training_rows(table, "2026-12-14", seasons=3)) == 3


def test_trees_learn_what_a_straight_line_cannot():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    columns = sorted({*tree_columns(), *feature_columns("pts")})
    table = pd.DataFrame(rng.normal(size=(8000, len(columns))), columns=columns)
    # Only a big value of rest_days matters, which is a step and not a line.
    truth = 15 + 6 * (table["rest_days"] > 1)
    table["pts"] = rng.poisson(truth)
    model = TreeStatModel.fit("pts", table)
    gap = lambda mean: np.abs(mean - truth).mean()
    assert gap(model.predict_mean(table)) < 0.6 * gap(model.base.predict_mean(table))
