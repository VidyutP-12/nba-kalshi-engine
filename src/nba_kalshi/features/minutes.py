"""Expected minutes tonight, from the feature table. The live model starts from this."""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ["minutes_season", "minutes_decay", "minutes_last1", "minutes_last3", "minutes_last5", "extra_missing_pts"]


def _matrix(table: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.ones(len(table)), table[COLUMNS].to_numpy(dtype=float)])


def expected_minutes(train: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """Fit on past games, predict ``table``. NaN where a player has too little history."""
    train = train.dropna(subset=COLUMNS)
    coefficients, *_ = np.linalg.lstsq(_matrix(train), train["minutes"].to_numpy(dtype=float), rcond=None)
    return np.clip(_matrix(table) @ coefficients, 1, 42)
