"""Save a snapshot of every open Kalshi NBA player-prop market to the database.

Usage (from the project root, venv active):
    python scripts/snapshot_kalshi.py

Run it whenever you like (e.g. a few times a day, and shortly before games).
Each run adds one timestamped row per market, building our own price
history for evaluating the model against the market later.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone

from nba_kalshi.config import load_settings
from nba_kalshi.logging_setup import configure_logging
from nba_kalshi.markets.kalshi_client import NBA_PROP_SERIES, KalshiClient
from nba_kalshi.markets.parsing import parse_market
from nba_kalshi.storage.db import connect, insert_market_snapshots

logger = logging.getLogger("snapshot_kalshi")


def main() -> int:
    settings = load_settings()
    configure_logging(settings.log_level, settings.data_dir / "logs" / "snapshot_kalshi.log")
    client = KalshiClient()
    conn = connect(settings.db_path)
    snapshot_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    total = 0
    for series in NBA_PROP_SERIES:
        try:
            raw_markets = client.get_markets(series, status="open")
        except Exception:
            logger.exception("Could not fetch %s", series)
            continue
        parsed = [m for m in (parse_market(r) for r in raw_markets) if m is not None]
        skipped = len(raw_markets) - len(parsed)
        if skipped:
            logger.warning("%s: skipped %d markets that could not be parsed", series, skipped)
        total += insert_market_snapshots(conn, snapshot_ts, parsed)

        # A quick human-readable preview of the tightest markets.
        quoted = sorted((m for m in parsed if m.spread is not None), key=lambda m: m.spread)
        for m in quoted[:3]:
            logger.info(
                "  %-24s %s >= %-3d YES %.2f/%.2f  NO ask %s  spread %.2f",
                m.player_name, m.stat, m.threshold, m.yes_bid, m.yes_ask,
                "none" if m.no_ask is None else f"{m.no_ask:.2f}", m.spread,
            )

    # Save the injury report next to the prices, so we know what traders knew.
    # A problem here must never cost us a price snapshot.
    try:
        from ingest_injuries import save_latest

        save_latest(conn, settings)
    except Exception:
        logger.exception("Could not save the injury report")

    logger.info("Snapshot %s complete: %d markets saved", snapshot_ts, total)
    conn.close()
    return 0 if total else 1


if __name__ == "__main__":
    sys.exit(main())
