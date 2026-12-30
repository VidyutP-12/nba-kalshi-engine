"""Download NBA player game logs, team game logs and the schedule into the local SQLite database.

Usage (from the project root, venv active):
    python scripts/ingest_nba.py                          # current + previous season
    python scripts/ingest_nba.py --seasons 2023-24 2024-25
    python scripts/ingest_nba.py --refresh                # ignore cache for current season
    python scripts/ingest_nba.py --playoffs               # also download playoffs

Safe to run as often as you like: cached seasons are not re-downloaded and
the database upsert never creates duplicate rows.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date

from nba_kalshi.config import load_settings
from nba_kalshi.data.nba_stats import (
    load_season_game_logs,
    parse_game_logs,
    parse_team_game_logs,
    season_for_date,
)
from nba_kalshi.data.schedule import load_season_schedule, parse_schedule
from nba_kalshi.logging_setup import configure_logging
from nba_kalshi.storage.db import (
    connect,
    count_rows,
    upsert_player_game_logs,
    upsert_schedule,
    upsert_team_game_logs,
)

logger = logging.getLogger("ingest_nba")


def default_seasons(today: date) -> list[str]:
    """Previous season and current season, e.g. ['2025-26', '2026-27']."""
    current = season_for_date(today)
    start = int(current[:4])
    previous = f"{start - 1}-{start % 100:02d}"
    return [previous, current]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seasons", nargs="+", help="Seasons like 2025-26 (default: previous + current)")
    parser.add_argument("--playoffs", action="store_true", help="Also download playoff games")
    parser.add_argument("--refresh", action="store_true", help="Re-download even if cached")
    args = parser.parse_args(argv)

    settings = load_settings()
    configure_logging(settings.log_level, settings.data_dir / "logs" / "ingest_nba.log")

    seasons = args.seasons or default_seasons(date.today())
    season_types = ["Regular Season", "Playoffs"] if args.playoffs else ["Regular Season"]
    conn = connect(settings.db_path)

    # Each log type has its own parser and its own table.
    log_types = {
        "player": (parse_game_logs, upsert_player_game_logs),
        "team": (parse_team_game_logs, upsert_team_game_logs),
    }

    failures = 0
    for season in seasons:
        for season_type in season_types:
            for log_type, (parse, save) in log_types.items():
                try:
                    raw = load_season_game_logs(
                        season,
                        season_type,
                        settings.raw_cache_dir,
                        delay_seconds=settings.nba_request_delay_seconds,
                        refresh=args.refresh,
                        log_type=log_type,
                    )
                    save(conn, parse(raw, season, season_type))
                except Exception:
                    logger.exception("Failed to load %s %s %s logs", season, season_type, log_type)
                    failures += 1
        try:
            raw = load_season_schedule(
                season,
                settings.raw_cache_dir,
                delay_seconds=settings.nba_request_delay_seconds,
                refresh=args.refresh,
            )
            upsert_schedule(conn, parse_schedule(raw, season))
        except Exception:
            logger.exception("Failed to load %s schedule", season)
            failures += 1
        logger.info("%s now has %d player rows in the database", season, count_rows(conn, season))

    logger.info("Done. Database: %s (%d player rows)", settings.db_path, count_rows(conn))
    conn.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
