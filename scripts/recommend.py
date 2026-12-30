"""Today's paper picks: the best value we see after fees, with reasons and risks.

Usage (from the project root, venv active):
    python scripts/snapshot_kalshi.py      # fresh prices, injuries and forecasts
    python scripts/recommend.py

This is a paper exercise for judging the model. It places no trades and is
not financial advice. Rules and limits are at the top of
src/nba_kalshi/recommend.py. An empty list is a normal and useful answer.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime

from nba_kalshi.config import load_settings
from nba_kalshi.data.injury_report import EASTERN
from nba_kalshi.evaluation.market import score
from nba_kalshi.forecasting import MODEL_VERSION, forecast_markets
from nba_kalshi.recommend import BUCKETS, PROVEN_GAMES, choose, explain
from nba_kalshi.storage.db import connect, last_predictions, player_statuses

MAX_PRICE_AGE_MINUTES = 30


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--now", type=datetime.fromisoformat, help="pretend it is this Eastern time (for testing)")
    args = parser.parse_args(argv)
    now = (args.now or datetime.now(EASTERN)).replace(tzinfo=EASTERN)

    conn = connect(load_settings().db_path)
    forecasts = forecast_markets(conn, now)
    statuses = player_statuses(conn, now.date().isoformat(), now.strftime("%Y-%m-%dT%H:%M"))
    proven = len({row["game_id"] for row in score(conn, last_predictions(conn, MODEL_VERSION))})
    conn.close()

    if proven < PROVEN_GAMES:
        print(f"UNPROVEN: model {MODEL_VERSION} has {proven} scored games and needs {PROVEN_GAMES}. Paper only.\n")
    if not forecasts.games:
        print("No more games today.")
        return 0
    if not forecasts.has_injury_report or not forecasts.rows:
        print("No picks: today's prices or injury report are missing. Run scripts/snapshot_kalshi.py first.")
        return 1
    age = (now - datetime.fromisoformat(forecasts.rows[0]["snapshot_ts"])).total_seconds() / 60
    if age > MAX_PRICE_AGE_MINUTES:
        print(f"No picks: the prices are {age:.0f} minutes old. Run scripts/snapshot_kalshi.py first.")
        return 1
    if forecasts.unplayed:
        print(f"Warning: results are missing for {forecasts.unplayed} earlier games, so recent form is out of date.\n")

    picks, left_out = choose(forecasts.rows)
    matchups = {g["game_id"]: f"{g['away_abbr']} at {g['home_abbr']}" for g in forecasts.games}
    print(f"{len(forecasts.rows)} markets in {len(matchups)} games, prices {age:.0f} minutes old.")
    if not picks:
        print("\nNO OPPORTUNITIES: nothing is worth its price after fees.")
    for _, bucket in BUCKETS:
        group = [p for p in picks if p.bucket == bucket]
        if group:
            print(f"\n=== {bucket} ===")
        for pick in group:
            row, side = pick.row, pick.side
            print(f"\n{side.side} on {row['player_name']} {row['threshold']}+ {row['stat']} at ${side.ask_price:.2f}"
                  f"  ({matchups[row['game_id']]})")
            print(f"  Chance: ours {pick.ours:.0%}, Kalshi {pick.market:.0%}, average {side.p_win:.0%}. "
                  f"Needs {side.break_even_probability:.0%} to break even.")
            print(f"  Value: {side.expected_value * 100:+.1f} cents per contract after fees. "
                  f"Pays {side.gross_multiplier:.1f}x if it wins.")
            reasons, against = explain(
                pick, forecasts.facts[row["game_id"], row["player_id"]], statuses.get(row["player_id"], ""))
            for text in reasons:
                print(f"  + {text}")
            for text in against:
                print(f"  - {text}")
    print("\nLeft out:")
    for reason, count in sorted(left_out.items(), key=lambda item: -item[1]):
        print(f"  {count:>4}  {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
