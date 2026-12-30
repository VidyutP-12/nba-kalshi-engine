"""Build the dashboard page and open it in your browser.

Usage (from the project root, venv active):
    python scripts/build_dashboard.py              # build and open
    python scripts/build_dashboard.py --no-open    # only build

The page is reports/generated/dashboard.html (not tracked by Git). Every scheduled
snapshot rebuilds it, so you can bookmark the file.
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

from nba_kalshi.config import PROJECT_ROOT, load_settings
from nba_kalshi.dashboard import render
from nba_kalshi.data.injury_report import EASTERN
from nba_kalshi.evaluation.market import score
from nba_kalshi.forecasting import MODEL_VERSION, Forecasts, forecast_markets
from nba_kalshi.storage.db import connect, last_predictions, player_statuses

PAGE = PROJECT_ROOT / "reports" / "generated" / "dashboard.html"


def build(conn, now: datetime, forecasts: Forecasts | None = None) -> Path:
    """Write the page. Pass ``forecasts`` if you already have them, to save time."""
    forecasts = forecasts or forecast_markets(conn, now)
    statuses = player_statuses(conn, now.date().isoformat(), now.strftime("%Y-%m-%dT%H:%M"))
    scored = score(conn, last_predictions(conn, MODEL_VERSION))
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(render(forecasts, statuses, scored, now), encoding="utf-8")
    return PAGE


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--now", type=datetime.fromisoformat, help="pretend it is this Eastern time (for testing)")
    args = parser.parse_args(argv)
    now = (args.now or datetime.now(EASTERN)).replace(tzinfo=EASTERN)
    conn = connect(load_settings().db_path)
    page = build(conn, now)
    conn.close()
    print(f"Saved {page}")
    if not args.no_open:
        webbrowser.open(page.as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
