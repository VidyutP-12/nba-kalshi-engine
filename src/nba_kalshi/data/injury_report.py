"""Download and parse the NBA's official injury report.

The league publishes a PDF every 15 minutes, at a predictable address:
    .../Injury-Report_2026-12-29_05_00PM.pdf      (times are US Eastern)
Old reports stay online, so we can also fetch what was known on past days.

How the parsing works
    A PDF stores where to draw text, not a table, so spaces and line breaks
    come out unreliably. Instead of rebuilding the table we delete all spaces
    and look for each known player, which appears as:
        "Porter Jr., Michael   Questionable"  ->  "porterjr,michaelquestionable"
    The most recent game date before that spot tells us which game it is for.
"""

from __future__ import annotations

import io
import logging
import re
import time
import unicodedata
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests

from nba_kalshi.markets.names import name_key

logger = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")
BASE_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{stamp}.pdf"
STATUSES = ("out", "doubtful", "questionable", "probable", "available")
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.nba.com/"}


def report_stamp(when: datetime) -> str:
    """datetime(2026, 12, 29, 17, 0) -> '2026-12-29_05_00PM' (Eastern time)."""
    return when.strftime("%Y-%m-%d_%I_%M%p")


def download_report(
    when: datetime, cache_dir: Path, http_get: Callable[..., Any] = requests.get
) -> bytes | None:
    """The PDF for one Eastern time, or None if it was never published. Cached on disk."""
    stamp = report_stamp(when)
    path = cache_dir / "injury" / f"{stamp}.pdf"
    if path.exists():
        return path.read_bytes()
    response = http_get(BASE_URL.format(stamp=stamp), headers=HEADERS, timeout=30)
    if response.status_code in (403, 404):  # how the site says "no such file"
        return None
    response.raise_for_status()
    if not response.content.startswith(b"%PDF"):
        raise ValueError(f"Injury report {stamp} is not a PDF")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return response.content


def latest_report(
    now: datetime,
    cache_dir: Path,
    http_get: Callable[..., Any] = requests.get,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[datetime, bytes] | None:
    """The newest report published at or before ``now`` (Eastern), looking back two hours."""
    when = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
    for _ in range(8):
        pdf = download_report(when, cache_dir, http_get)
        if pdf is not None:
            return when, pdf
        sleep(0.5)
        when -= timedelta(minutes=15)
    return None


def pdf_text(pdf: bytes) -> str:
    """All text in a PDF, in reading order."""
    from pypdf import PdfReader  # imported here so other modules work without it

    return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)


def _squash(text: str) -> str:
    """Lowercase, no accents, and nothing but letters, digits, commas and slashes."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9,/]", "", plain)


def parse_report(text: str, players: dict[int, str]) -> list[dict[str, Any]]:
    """Find every known player in the report.

    Args:
        players: player_id -> name, as spelled by stats.nba.com. Players who
            are not in it (never played this season) are ignored.
    """
    squashed = _squash(text)
    dates = [
        (m.end(), f"{m[3]}-{m[1]}-{m[2]}") for m in re.finditer(r"(\d\d)/(\d\d)/(20\d\d)", squashed)
    ]
    rows: list[dict[str, Any]] = []
    for player_id, name in players.items():
        first, *rest = name_key(name).split()
        if not rest:
            continue
        last = "".join(rest)
        # Some names are listed family name first, so accept both orders.
        orders = f"{last}(?:jr|sr|iii|ii|iv)?,{first}|{first},{last}"
        for match in re.finditer(rf"(?:{orders})({'|'.join(STATUSES)})", squashed):
            game_date = next((d for end, d in reversed(dates) if end <= match.start()), None)
            if game_date is not None:
                rows.append(
                    {"game_date": game_date, "player_id": player_id, "player_name": name, "status": match[1]}
                )
    if not rows and "injuryreport" in squashed and dates:
        logger.warning("Injury report has games but no known players; its layout may have changed")
    return rows
