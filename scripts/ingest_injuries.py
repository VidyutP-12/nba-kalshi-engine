"""Save the NBA's official injury report to the database.

Usage (from the project root, venv active):
    python scripts/ingest_injuries.py                       # the newest report
    python scripts/ingest_injuries.py --since 2026-10-20    # also every past day

For past days it takes the 5:00 PM Eastern report, plus the one published just
before each price snapshot you saved. Reports already on disk are not
downloaded again.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date, datetime, timedelta

from nba_kalshi.config import load_settings
from nba_kalshi.data.injury_report import EASTERN, download_report, latest_report, parse_report, pdf_text
from nba_kalshi.data.nba_stats import season_for_date
from nba_kalshi.logging_setup import configure_logging
from nba_kalshi.storage.db import connect, save_injury_report

logger = logging.getLogger("ingest_injuries")
PAST_HOUR = 17


def known_players(conn, season: str) -> dict[int, str]:
    rows = conn.execute("SELECT DISTINCT player_id, player_name FROM player_game_logs WHERE season = ?", (season,))
    return {row["player_id"]: row["player_name"] for row in rows}


def save(conn, when: datetime, pdf: bytes, players: dict[int, str]) -> int:
    rows = parse_report(pdf_text(pdf), players)
    save_injury_report(conn, when.strftime("%Y-%m-%dT%H:%M"), rows)
    return len(rows)


def save_latest(conn, settings) -> int:
    now = datetime.now(EASTERN)
    found = latest_report(now, settings.raw_cache_dir)
    if found is None:
        logger.warning("No injury report published in the last two hours")
        return 0
    when, pdf = found
    count = save(conn, when, pdf, known_players(conn, season_for_date(now.date())))
    logger.info("Injury report %s ET: %d known players listed", when.strftime("%Y-%m-%d %H:%M"), count)
    return count


def past_times(conn, since: date) -> list[datetime]:
    """5 PM on every past day, and the quarter hour before every saved snapshot."""
    now = datetime.now(EASTERN)
    days = (now.date() - since).days
    times = {datetime(d.year, d.month, d.day, PAST_HOUR, tzinfo=EASTERN) for d in (since + timedelta(n) for n in range(days))}
    for (snapshot_ts,) in conn.execute("SELECT DISTINCT snapshot_ts FROM kalshi_market_snapshots"):
        taken = datetime.fromisoformat(snapshot_ts).astimezone(EASTERN)
        times.add(taken.replace(minute=taken.minute - taken.minute % 15, second=0))
    return sorted(t for t in times if t.date() >= since)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", type=date.fromisoformat, help="first past day, YYYY-MM-DD")
    args = parser.parse_args(argv)
    settings = load_settings()
    configure_logging(settings.log_level, settings.data_dir / "logs" / "ingest_injuries.log")
    logging.getLogger("nba_kalshi.storage.db").setLevel(logging.WARNING)  # one line per report is plenty
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    conn = connect(settings.db_path)

    failures = 0
    for when in past_times(conn, args.since) if args.since else []:
        try:
            pdf = download_report(when, settings.raw_cache_dir)
            count = save(conn, when, pdf, known_players(conn, season_for_date(when.date()))) if pdf else None
            logger.info("%s: %s", when.strftime("%Y-%m-%d %I:%M %p"), "no report" if count is None else f"{count} players")
        except Exception:
            logger.exception("Failed on %s", when)
            failures += 1
        time.sleep(0.3)  # be polite

    save_latest(conn, settings)
    total = conn.execute("SELECT COUNT(DISTINCT report_time), COUNT(*) FROM injury_reports").fetchone()
    logger.info("Database now has %d reports, %d rows", total[0], total[1])
    conn.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
