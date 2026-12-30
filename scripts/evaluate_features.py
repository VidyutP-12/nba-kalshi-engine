"""Which features really help? Add each one to a simple model and score it on unseen games.

Usage (from the project root, venv active):
    python scripts/evaluate_features.py

Method
    1. Start with a "form" model: a linear regression on the season average
       and the decayed recent average.
    2. Add one group of features, refit on the TRAINING games, and measure the
       average miss on later TEST games.
    3. Report the change. Negative is good: the miss got smaller.

Two separate train/test splits are used, because one lucky split proves
nothing. "margin" is a rough 95% margin of error: when the change is smaller
than its margin, we cannot tell the feature from noise.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from nba_kalshi.config import load_settings
from nba_kalshi.features.builder import STATS, build_features, load_tables
from nba_kalshi.storage.db import connect

MIN_GAMES, MIN_MINUTES = 20, 20.0


def feature_groups(stat: str) -> dict[str, list[str]]:
    return {
        "recent minutes": ["minutes_decay", "minutes_season"],
        "opponent defense": ["opp_def"],
        "pace, both teams": ["team_pace", "opp_pace"],
        "home or away": ["is_home"],
        "back-to-back": ["back_to_back"],
        "missing teammates": [f"missing_{stat}"],
    }


def misses(train: pd.DataFrame, test: pd.DataFrame, columns: list[str], stat: str) -> np.ndarray:
    """Fit a linear regression on train; return the size of each miss on test."""

    def matrix(df: pd.DataFrame) -> np.ndarray:
        return np.column_stack([np.ones(len(df)), df[columns].to_numpy(dtype=float)])

    coefficients, *_ = np.linalg.lstsq(matrix(train), train[stat].to_numpy(dtype=float), rcond=None)
    return np.abs(matrix(test) @ coefficients - test[stat].to_numpy(dtype=float))


def margin(change: np.ndarray, game_ids: pd.Series) -> float:
    """1.96 standard errors, treating players in the same game as related."""
    per_game = pd.Series(change - change.mean()).groupby(game_ids.to_numpy()).sum()
    return 1.96 * float(np.sqrt((per_game**2).sum())) / len(change)


def main() -> int:
    conn = connect(load_settings().db_path)
    table = build_features(*load_tables(conn))
    conn.close()

    table = table[(table["games_before"] >= MIN_GAMES) & (table["minutes_season"] >= MIN_MINUTES)]
    table = table.dropna(subset=["opp_def", "opp_pace", "team_pace"])
    last, this = table[table["season"] == "2025-26"], table[table["season"] == "2026-27"]
    middle = sorted(last["game_date"])[len(last) // 2]
    splits = {
        "A: train 2025-26, test 2026-27": (last, this),
        "B: train first part of 2025-26, test the rest": (
            last[last["game_date"] < middle],
            last[last["game_date"] >= middle],
        ),
    }

    for name, (train, test) in splits.items():
        print(f"\nSplit {name} ({len(test):,} test games)")
        for stat in STATS:
            form = [f"{stat}_season", f"{stat}_decay"]
            baseline = misses(train, test, form, stat)
            print(f"  {stat}: form only, average miss {baseline.mean():.3f}")
            for label, extra in feature_groups(stat).items():
                change = misses(train, test, form + extra, stat) - baseline
                m = margin(change, test["game_id"])
                verdict = "helps" if change.mean() < -m else "hurts" if change.mean() > m else "can't tell"
                print(f"    + {label:<18} {change.mean():+.3f}  (margin {m:.3f})  {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
