"""Download and parse the NBA season schedule from stats.nba.com (via nba_api).

Game logs only cover games that have been played. The schedule also has the
*future* games, which we need for rest days, back-to-backs and matching
Kalshi markets to games.

Raw shape (abridged):
    {"leagueSchedule": {"gameDates": [{"games": [
        {"gameId": "0022600450", "gameStatus": 1,
         "gameDateEst": "2026-12-29T00:00:00Z",
         "gameDateTimeUTC": "2026-12-30T00:00:00Z",
         "homeTeam": {"teamTricode": "DAL"}, "awayTeam": {"teamTricode": "MIA"}}
    ]}]}}
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from nba_kalshi.data.nba_stats import RawResponse, cache_is_fresh, download_with_retry

logger = logging.getLogger(__name__)

# The first three digits of a game id say what kind of game it is.
# Preseason (001) and All-Star (003) games are left out on purpose.
GAME_TYPES: dict[str, str] = {
    "002": "Regular Season",
    "004": "Playoffs",
    "005": "Play-In",
    "006": "NBA Cup Final",  # does not count in regular-season stats
}


def fetch_schedule_from_nba_api(season: str) -> RawResponse:
    """Make one real request for a season's full schedule."""
    from nba_api.stats.endpoints import scheduleleaguev2

    return scheduleleaguev2.ScheduleLeagueV2(season=season, timeout=60).get_dict()


def load_season_schedule(
    season: str,
    cache_dir: Path,
    *,
    delay_seconds: float = 1.0,
    refresh: bool = False,
    max_age_hours: float = 6.0,
    fetcher: Callable[[str], RawResponse] = fetch_schedule_from_nba_api,
    today: date | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RawResponse:
    """Return the raw schedule, using the same cache rules as the game logs."""
    path = cache_dir / "nba" / f"schedule_{season}.json"
    if not refresh and cache_is_fresh(path, season, today or date.today(), max_age_hours):
        logger.info("Using cached %s schedule (%s)", season, path.name)
        return json.loads(path.read_text(encoding="utf-8"))
    return download_with_retry(
        path, f"{season} schedule", lambda: fetcher(season), delay_seconds=delay_seconds, sleep=sleep
    )


def parse_schedule(raw: RawResponse, season: str) -> list[dict[str, Any]]:
    """Turn the raw schedule into one row dict per game.

    Skips preseason and All-Star games, and games whose teams are not known
    yet (for example, later NBA Cup or playoff rounds).
    """
    rows: list[dict[str, Any]] = []
    undecided = 0
    for game_day in raw["leagueSchedule"]["gameDates"]:
        for game in game_day["games"]:
            game_id = str(game["gameId"])
            game_type = GAME_TYPES.get(game_id[:3])
            if game_type is None:
                continue
            home = game["homeTeam"].get("teamTricode")
            away = game["awayTeam"].get("teamTricode")
            if not home or not away or "TBD" in (home, away):
                undecided += 1
                continue
            rows.append(
                {
                    "game_id": game_id,
                    "season": season,
                    "game_type": game_type,
                    "game_date": str(game["gameDateEst"])[:10],  # US Eastern date, like the game logs
                    "tipoff_utc": game.get("gameDateTimeUTC"),
                    "home_abbr": home,
                    "away_abbr": away,
                    "status": int(game["gameStatus"]),  # 1 = scheduled, 2 = live, 3 = final
                }
            )
    logger.info("Parsed %d scheduled games for %s (%d with teams undecided)", len(rows), season, undecided)
    return rows
