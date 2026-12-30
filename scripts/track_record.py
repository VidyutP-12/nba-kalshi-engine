"""Our real track record: forecasts saved before tip-off, scored after the games.

Usage (from the project root, venv active):
    python scripts/track_record.py

Every price snapshot also saves our forecasts, and they are never changed.
This takes the last one before each tip-off. It is a paper exercise for judging the
model, not advice.
"""

from __future__ import annotations

import argparse
import sys

from nba_kalshi.config import load_settings
from nba_kalshi.evaluation.market import print_report, score
from nba_kalshi.forecasting import MODEL_VERSION
from nba_kalshi.storage.db import connect, last_predictions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", default=MODEL_VERSION, help="which model version to score")
    args = parser.parse_args(argv)
    conn = connect(load_settings().db_path)
    saved = last_predictions(conn, args.version)
    scored = score(conn, saved)
    conn.close()
    if not scored:
        print(f"{len(saved)} forecasts saved, but none of those games have results yet. Try again tomorrow.")
        return 0
    print(f"Model {args.version}, {scored[0]['game_date']} to {scored[-1]['game_date']}")
    print_report(scored)
    return 0


if __name__ == "__main__":
    sys.exit(main())
