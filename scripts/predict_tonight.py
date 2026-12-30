"""Our probabilities next to Kalshi's prices, for today's games that have not started.

Usage (from the project root, venv active):
    python scripts/ingest_nba.py          # latest results first
    python scripts/snapshot_kalshi.py     # fresh prices and injury report
    python scripts/predict_tonight.py

It lists the markets where we disagree with Kalshi most. A big gap usually
means the market knows something we do not, so treat this as a list
of things to investigate. It places no bets and is not advice.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime

from nba_kalshi.config import load_settings
from nba_kalshi.data.injury_report import EASTERN
from nba_kalshi.forecasting import forecast_markets
from nba_kalshi.storage.db import connect

MAX_SPREAD = 0.10  # wider than this and the price tells us little


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top", type=int, default=15, help="how many markets to list")
    parser.add_argument("--now", type=datetime.fromisoformat, help="pretend it is this Eastern time (for testing)")
    args = parser.parse_args(argv)
    now = (args.now or datetime.now(EASTERN)).replace(tzinfo=EASTERN)

    conn = connect(load_settings().db_path)
    forecasts = forecast_markets(conn, now)
    statuses = {  # player_id -> today's latest status
        row["player_id"]: row["status"] for row in conn.execute(
            "SELECT player_id, status, MAX(report_time) FROM injury_reports "
            "WHERE game_date = ? AND report_time <= ? GROUP BY player_id",
            (now.date().isoformat(), now.strftime("%Y-%m-%dT%H:%M")))
    }
    conn.close()
    if not forecasts.games:
        print("No more games today.")
        return 0
    if forecasts.unplayed:
        print(f"Warning: results are missing for {forecasts.unplayed} earlier games. Run scripts/ingest_nba.py first.")
    if not forecasts.has_injury_report:
        print("Warning: no injury report saved for today. Run scripts/ingest_injuries.py first.")

    matchups = {g["game_id"]: f"{g['away_abbr']}@{g['home_abbr']}" for g in forecasts.games}
    compared = []
    for row in forecasts.rows:
        if row["yes_ask"] - row["yes_bid"] <= MAX_SPREAD:
            kalshi = (row["yes_bid"] + row["yes_ask"]) / 2
            compared.append((row["p_yes"] - kalshi, kalshi, row))
    if not compared:
        print("No prices saved for these games. Run scripts/snapshot_kalshi.py first.")
        return 1

    compared.sort(key=lambda item: -abs(item[0]))
    print(f"{len(matchups)} games to come, {len(compared)} markets compared. "
          f"Prices from {compared[0][2]['snapshot_ts']} (UTC).")
    print(f"Average gap between us and Kalshi: {sum(abs(c[0]) for c in compared) / len(compared):.1%}\n")
    print(f"{'game':<8} {'player':<25} {'market':<9} {'we expect':>9} {'ours':>5} {'Kalshi':>6} {'gap':>5}  injury report")
    for gap, kalshi, row in compared[: args.top]:
        market = f"{row['threshold']}+ {row['stat']}"
        print(f"{matchups[row['game_id']]:<8} {row['player_name']:<25} {market:<9} {row['mean']:>9.1f} "
              f"{row['p_yes']:>5.0%} {kalshi:>6.0%} {gap:>+5.0%}  {statuses.get(row['player_id'], '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
