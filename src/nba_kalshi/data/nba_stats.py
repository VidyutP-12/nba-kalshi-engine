"""Download and parse NBA player and team game logs from stats.nba.com (via nba_api).

The pipeline for one season has three steps, each a separate function so
each can be tested on its own:

    fetch (network, slow, can fail)  ->  cache (raw JSON on disk)  ->  parse (pure Python)

Caching rules
    - Past seasons never change, so once cached they are never downloaded again.
    - The current season gains games every night, so its cache expires after
      ``max_age_hours`` (or immediately with ``refresh=True``).

Being polite to stats.nba.com
    It is an unofficial API that blocks clients that hammer it. We wait
    ``delay_seconds`` before every request and retry failures with
    exponential backoff (wait 2 s, then 4 s, then 8 s ...).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

RawResponse = dict[str, Any]
Fetcher = Callable[[str, str], RawResponse]

SEASON_TYPES = ("Regular Season", "Playoffs")


def season_for_date(day: date) -> str:
    """Return the NBA season label for a date, e.g. 2026-12-20 -> '2026-27'.

    A season starts in October and ends in June, so October-December
    belong to the season that *starts* that year.
    """
    start_year = day.year if day.month >= 10 else day.year - 1
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def fetch_from_nba_api(season: str, season_type: str) -> RawResponse:
    """Make one real request to stats.nba.com for all player game logs in a season."""
    # Imported here, not at the top, so tests and other modules don't need
    # nba_api's network setup just to import this file.
    from nba_api.stats.endpoints import leaguegamelog

    endpoint = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star=season_type,
        player_or_team_abbreviation="P",
        timeout=60,
    )
    return endpoint.get_dict()


def fetch_team_logs_from_nba_api(season: str, season_type: str) -> RawResponse:
    """Same endpoint as above, but one row per *team* per game ("T" instead of "P")."""
    from nba_api.stats.endpoints import leaguegamelog

    endpoint = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star=season_type,
        player_or_team_abbreviation="T",
        timeout=60,
    )
    return endpoint.get_dict()


def _cache_path(cache_dir: Path, season: str, season_type: str, log_type: str = "player") -> Path:
    slug = season_type.lower().replace(" ", "_")
    prefix = "leaguegamelog" if log_type == "player" else "leaguegamelog_team"
    return cache_dir / "nba" / f"{prefix}_{season}_{slug}.json"


def cache_is_fresh(path: Path, season: str, today: date, max_age_hours: float) -> bool:
    if not path.exists():
        return False
    if season != season_for_date(today):
        return True  # past seasons never change
    age_hours = (time.time() - path.stat().st_mtime) / 3600
    return age_hours < max_age_hours


def download_with_retry(
    path: Path,
    label: str,
    fetch: Callable[[], RawResponse],
    *,
    delay_seconds: float = 1.0,
    max_attempts: int = 4,
    sleep: Callable[[float], None] = time.sleep,
) -> RawResponse:
    """Call ``fetch`` (retrying on failure), save the result to ``path``, and return it.

    Shared by the game-log and schedule downloaders, so the retry and
    caching rules live in one place.
    """
    for attempt in range(1, max_attempts + 1):
        sleep(delay_seconds)
        try:
            logger.info("Downloading %s (attempt %d)", label, attempt)
            raw = fetch()
            break
        except Exception as exc:  # network errors come in many types
            if attempt == max_attempts:
                logger.error("Giving up on %s: %s", label, exc)
                raise
            backoff = 2**attempt
            logger.warning("Request failed (%s); retrying in %d s", exc, backoff)
            sleep(backoff)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw), encoding="utf-8")
    return raw


def load_season_game_logs(
    season: str,
    season_type: str,
    cache_dir: Path,
    *,
    delay_seconds: float = 1.0,
    refresh: bool = False,
    max_age_hours: float = 6.0,
    max_attempts: int = 4,
    log_type: str = "player",
    fetcher: Fetcher | None = None,
    today: date | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RawResponse:
    """Return the raw game-log response for a season, using the cache when possible.

    ``log_type`` is "player" (one row per player per game) or "team" (one row
    per team per game).
    ``fetcher``, ``today`` and ``sleep`` are parameters so tests can replace
    the network, the calendar and waiting with fakes ("dependency injection").
    """
    if season_type not in SEASON_TYPES:
        raise ValueError(f"season_type must be one of {SEASON_TYPES}, got {season_type!r}")
    if log_type not in ("player", "team"):
        raise ValueError(f"log_type must be 'player' or 'team', got {log_type!r}")
    if fetcher is None:
        fetcher = fetch_from_nba_api if log_type == "player" else fetch_team_logs_from_nba_api
    today = today or date.today()
    path = _cache_path(cache_dir, season, season_type, log_type)

    if not refresh and cache_is_fresh(path, season, today, max_age_hours):
        logger.info("Using cached %s %s %s logs (%s)", season, season_type, log_type, path.name)
        return json.loads(path.read_text(encoding="utf-8"))

    return download_with_retry(
        path,
        f"{season} {season_type} {log_type} logs",
        lambda: fetcher(season, season_type),
        delay_seconds=delay_seconds,
        max_attempts=max_attempts,
        sleep=sleep,
    )


def _parse_minutes(value: Any) -> float:
    """Minutes arrive as 34, 34.5 or '34:30' depending on the endpoint."""
    if value is None:
        return 0.0
    if isinstance(value, str) and ":" in value:
        mins, secs = value.split(":")
        return int(mins) + int(secs) / 60
    return float(value)


def parse_game_logs(raw: RawResponse, season: str, season_type: str) -> list[dict[str, Any]]:
    """Turn the raw API response into a list of row dicts for the database.

    The API returns a table as ``headers`` (column names) plus ``rowSet``
    (a list of lists). We zip them into dicts and rename/convert fields.
    """
    result_set = raw["resultSets"][0]
    headers: list[str] = result_set["headers"]
    rows: list[dict[str, Any]] = []

    for values in result_set["rowSet"]:
        r = dict(zip(headers, values))
        matchup: str = r["MATCHUP"]  # 'DAL vs. CHI' (home) or 'DAL @ CHI' (away)
        is_home = " vs. " in matchup
        opponent = matchup.split(" vs. " if is_home else " @ ")[-1].strip()
        wl = r.get("WL")
        rows.append(
            {
                "player_id": int(r["PLAYER_ID"]),
                "game_id": str(r["GAME_ID"]),
                "season": season,
                "season_type": season_type,
                "game_date": str(r["GAME_DATE"])[:10],
                "player_name": r["PLAYER_NAME"],
                "team_id": int(r["TEAM_ID"]),
                "team_abbr": r["TEAM_ABBREVIATION"],
                "opponent_abbr": opponent,
                "is_home": int(is_home),
                "win": None if wl not in ("W", "L") else int(wl == "W"),
                "minutes": _parse_minutes(r["MIN"]),
                "pts": int(r["PTS"]),
                "reb": int(r["REB"]),
                "ast": int(r["AST"]),
                "oreb": int(r["OREB"]),
                "dreb": int(r["DREB"]),
                "fg3m": int(r["FG3M"]),
                "stl": int(r["STL"]),
                "blk": int(r["BLK"]),
                "tov": int(r["TOV"]),
                "pf": int(r["PF"]),
                "fgm": int(r["FGM"]),
                "fga": int(r["FGA"]),
                "ftm": int(r["FTM"]),
                "fta": int(r["FTA"]),
                "plus_minus": None if r.get("PLUS_MINUS") is None else int(r["PLUS_MINUS"]),
            }
        )
    logger.info("Parsed %d rows for %s %s", len(rows), season, season_type)
    return rows


def parse_team_game_logs(raw: RawResponse, season: str, season_type: str) -> list[dict[str, Any]]:
    """Like ``parse_game_logs``, for team rows: each team's box score totals for one game."""
    result_set = raw["resultSets"][0]
    headers: list[str] = result_set["headers"]
    int_columns = (
        "PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA",
        "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF",
    )
    rows: list[dict[str, Any]] = []
    for values in result_set["rowSet"]:
        r = dict(zip(headers, values))
        matchup: str = r["MATCHUP"]
        is_home = " vs. " in matchup
        wl = r.get("WL")
        row: dict[str, Any] = {
            "team_id": int(r["TEAM_ID"]),
            "game_id": str(r["GAME_ID"]),
            "season": season,
            "season_type": season_type,
            "game_date": str(r["GAME_DATE"])[:10],
            "team_abbr": r["TEAM_ABBREVIATION"],
            "opponent_abbr": matchup.split(" vs. " if is_home else " @ ")[-1].strip(),
            "is_home": int(is_home),
            "win": None if wl not in ("W", "L") else int(wl == "W"),
            "minutes": _parse_minutes(r["MIN"]),  # 240 = 5 players x 48 min; more with overtime
        }
        row.update({col.lower(): int(r[col]) for col in int_columns})
        rows.append(row)
    logger.info("Parsed %d team rows for %s %s", len(rows), season, season_type)
    return rows
