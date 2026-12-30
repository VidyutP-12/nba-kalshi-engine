"""Replay past price snapshots with today's model and compare it with Kalshi.

Usage (from the project root, venv active):
    python scripts/compare_with_market.py               # the last 14 days
    python scripts/compare_with_market.py --days 60

For each finished game it goes back to the last snapshot before tip-off and
forecasts with only what was known then. This is good for trying out a new
model, but we design models after seeing these games, so it flatters us.
scripts/track_record.py is the fair test.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta

from nba_kalshi.config import load_settings
from nba_kalshi.data.injury_report import EASTERN
from nba_kalshi.evaluation.market import print_report, score
from nba_kalshi.forecasting import forecast_markets
from nba_kalshi.storage.db import connect


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=14)
    args = parser.parse_args(argv)
    conn = connect(load_settings().db_path)
    since = (datetime.now(EASTERN) - timedelta(days=args.days)).date().isoformat()
    times = sorted(
        datetime.fromisoformat(row[0]).astimezone(EASTERN)
        for row in conn.execute("SELECT DISTINCT snapshot_ts FROM kalshi_market_snapshots")
    )
    tipoffs = [
        (game_date, datetime.fromisoformat(tipoff)) for game_date, tipoff in conn.execute(
            "SELECT game_date, tipoff_utc FROM schedule WHERE tipoff_utc IS NOT NULL AND game_date >= ? "
            "AND game_id IN (SELECT game_id FROM player_game_logs)", (since,))
    ]
    needed = set()  # the last same-day snapshot before each tip-off
    for game_date, tipoff in tipoffs:
        before = [t for t in times if t < tipoff and t.date().isoformat() == game_date]
        needed.update(before[-1:])

    latest = {}  # ticker -> forecast; later snapshots replace earlier ones
    for when in sorted(needed):
        forecasts = forecast_markets(conn, when)
        if not forecasts.has_injury_report:
            print(f"Skipping {when:%Y-%m-%d %H:%M}: no injury report. "
                  f"Run: python scripts/ingest_injuries.py --since {when:%Y-%m-%d}")
            continue
        latest.update({row["ticker"]: row for row in forecasts.rows})
    scored = score(conn, list(latest.values()))
    conn.close()
    if not scored:
        print("No finished games with prices yet. Run ingest_nba.py the day after a snapshot.")
        return 1
    print_report(scored)
    return 0


if __name__ == "__main__":
    sys.exit(main())
