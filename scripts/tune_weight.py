"""Find the best mix of "last 10" and "whole season", then check it on a new season.

Usage (from the project root, venv active):
    python scripts/tune_weight.py
    python scripts/tune_weight.py --stat reb

The weight is chosen on 2025-26 (the TRAINING season) and scored on 2026-27
(the TEST season). Scoring it on the season that chose it would flatter it.
"""

from __future__ import annotations

import argparse
import sys

from compare_windows import collect_predictions
from nba_kalshi.config import load_settings
from nba_kalshi.evaluation.metrics import mean_absolute_error
from nba_kalshi.features.player import blended_average
from nba_kalshi.storage.db import connect

TRAIN_SEASON, TEST_SEASON = "2025-26", "2026-27"
WEIGHTS = [i / 10 for i in range(11)]  # 0.0, 0.1, ..., 1.0


def score_weight(actual: list, predicted: dict, weight: float) -> float:
    """Average miss when every prediction is a blend using this weight."""
    blends = [
        blended_average(recent, season, weight)
        for recent, season in zip(predicted["last 10"], predicted["whole season"])
    ]
    return mean_absolute_error(actual, blends)


def find_best_weight(actual: list, predicted: dict) -> float:
    """Try every weight in WEIGHTS and return the one with the smallest average miss."""
    best_weight = None
    best_miss = float("inf")  # infinity: any real score beats it
    for weight in WEIGHTS:
        miss = score_weight(actual, predicted, weight)
        print(f"  weight {weight:.1f}   average miss {miss:.3f}")
        # Exercise 9: if this miss is smaller than best_miss,
        # update best_miss AND best_weight. (3 lines)
    return best_weight


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stat", choices=("pts", "reb", "ast"), default="pts")
    args = parser.parse_args(argv)

    conn = connect(load_settings().db_path)
    data = {}
    for season in (TRAIN_SEASON, TEST_SEASON):
        rows = conn.execute(
            "SELECT * FROM player_game_logs WHERE season = ? ORDER BY player_id, game_date, game_id", (season,)
        ).fetchall()
        data[season] = collect_predictions(rows, args.stat)
    conn.close()

    print(f"Choosing the weight on {TRAIN_SEASON} ({args.stat}):")
    weight = find_best_weight(*data[TRAIN_SEASON])
    if weight is None:
        print("\nfind_best_weight returned None. Finish exercise 9 first.")
        return 1
    print(f"Best weight: {weight}")

    actual, predicted = data[TEST_SEASON]
    print(f"\nChecking it on {TEST_SEASON} ({len(actual):,} games it has never seen):")
    print(f"  blend, weight {weight}   {score_weight(actual, predicted, weight):.3f}")
    for name in ("last 10", "last 20", "whole season"):
        print(f"  {name:<19}{mean_absolute_error(actual, predicted[name]):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
