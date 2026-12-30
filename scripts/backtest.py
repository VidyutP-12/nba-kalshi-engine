"""Walk-forward backtest of this season, against a simple rival.

Usage (from the project root, venv active):
    python scripts/backtest.py

See src/nba_kalshi/evaluation/backtest.py for how it works. "history" is how often
the player reached the number in his earlier games this season.
"""

from __future__ import annotations

import sys
from datetime import date

from nba_kalshi.config import load_settings
from nba_kalshi.data.nba_stats import season_for_date
from nba_kalshi.evaluation.backtest import THRESHOLDS, season_table, walk_forward
from nba_kalshi.evaluation.metrics import bootstrap_by_group, brier_score
from nba_kalshi.storage.db import connect


def main() -> int:
    season = season_for_date(date.today())
    conn = connect(load_settings().db_path)
    table, with_report, total = season_table(conn, season)
    conn.close()
    print(f"Season {season}: injury report available for {with_report} of {total} games "
          "(the others use who actually played, which is hindsight)")
    questions = walk_forward(table, season).questions

    print("\nBrier score (lower is better). 'Difference' is ours minus history: below zero means we were better.")
    print(f"{'stat':<5} {'month':<8} {'games':>5} {'ours':>7} {'history':>8} {'difference':>11}   95% range")
    for stat in THRESHOLDS:
        rows = [q for q in questions if q["stat"] == stat]
        for month in (*sorted({q["month"] for q in rows}), "all"):
            part = [q for q in rows if month in (q["month"], "all")]
            won = [q["won"] for q in part]
            gaps = [(q["ours"] - q["won"]) ** 2 - (q["history"] - q["won"]) ** 2 for q in part]
            games = [q["game_id"] for q in part]
            difference, low, high = bootstrap_by_group(gaps, games)
            print(f"{stat:<5} {month:<8} {len(set(games)):>5} {brier_score([q['ours'] for q in part], won):>7.4f} "
                  f"{brier_score([q['history'] for q in part], won):>8.4f} {difference:>+11.4f}   {low:+.4f} to {high:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
