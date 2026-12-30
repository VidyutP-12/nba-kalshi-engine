"""Tonight's scores and play-by-play from the NBA's public live feed (about 10 to 30 seconds behind)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import requests

from nba_kalshi.data.play_by_play import REGULATION, Game, elapsed_seconds

BASE_URL = "https://cdn.nba.com/static/json/liveData"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.nba.com/", "Accept": "application/json"}


def _get(path: str, http_get: Callable[..., Any]) -> dict[str, Any]:
    response = http_get(f"{BASE_URL}/{path}", headers=HEADERS, timeout=10)
    response.raise_for_status()
    return response.json()


def scoreboard(http_get: Callable[..., Any] = requests.get) -> list[dict[str, Any]]:
    """Today's games: id, teams, score, status (1 = not started, 2 = live, 3 = over) and clock."""
    games = []
    for g in _get("scoreboard/todaysScoreboard_00.json", http_get)["scoreboard"]["games"]:
        period, clock = int(g.get("period") or 0), g.get("gameClock") or ""
        games.append(dict(
            game_id=g["gameId"], status=int(g["gameStatus"]), text=g["gameStatusText"].strip(), tipoff_utc=g["gameTimeUTC"],
            home=g["homeTeam"]["teamTricode"], away=g["awayTeam"]["teamTricode"],
            home_score=int(g["homeTeam"]["score"] or 0), away_score=int(g["awayTeam"]["score"] or 0),
            period=period, elapsed=elapsed_seconds(period, clock) if period and clock else 0.0,
        ))
    return games


def follow_game(game: dict[str, Any], http_get: Callable[..., Any] = requests.get) -> Game:
    """Replay one live game's events up to now. ``game`` is a row from ``scoreboard``."""
    events = _get(f"playbyplay/playbyplay_{game['game_id']}.json", http_get)["game"]["actions"]
    state = Game()
    for event in sorted(events, key=lambda e: e["orderNumber"]):
        state.apply(event)
    state.now = max(state.now, game["elapsed"])  # the clock runs on between events
    return state


def minutes_left(state: Game) -> float:
    return (REGULATION - state.now) / 60
