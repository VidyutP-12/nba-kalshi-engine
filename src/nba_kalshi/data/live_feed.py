"""Tonight's live scores and box scores, from Kalshi's public API (no account needed).

Prices and scores come from the same place, and both use the same player ids.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from nba_kalshi.data.play_by_play import REGULATION, elapsed_seconds
from nba_kalshi.markets.kalshi_client import KalshiClient
from nba_kalshi.markets.names import name_key
from nba_kalshi.markets.parsing import PropMarket
from nba_kalshi.models.live_model import WATCH

logger = logging.getLogger(__name__)
RECENT = 360  # a run is the change in the lead over the last 6 minutes of game time
STAT_NAMES = {"points": "pts", "field_goals_made": "pts", "three_points_made": "pts", "free_throws_made": "pts",
              "rebounds": "reb", "assists": "ast"}
FINISHED = {"closed", "complete", "finished", "final"}


@dataclass
class BoxLine:
    """One player's numbers so far. ``minutes`` counts a started minute as a whole one."""

    minutes: int = 0
    pts: int = 0
    reb: int = 0
    ast: int = 0
    fga: int = 0
    ftm: int = 0
    fouls: int = 0
    gained: int | None = None  # minutes added lately, or None if we were not watching yet
    disputed: frozenset[str] = frozenset()  # stats that Kalshi is checking, or that do not add up


@dataclass
class LiveGame:
    now: float = 0.0  # seconds of game time played
    home: int = 0
    away: int = 0
    run: int = 0  # how much the home team gained lately
    players: dict[str, BoxLine] = field(default_factory=dict)  # by name_key


def minutes_left(state: LiveGame) -> float:
    return (REGULATION - state.now) / 60


def read_line(stats: dict[str, Any]) -> BoxLine:
    """Kalshi leaves out numbers that are zero for some players."""
    number = lambda key: int(stats.get(key) or 0)
    disputed = {STAT_NAMES[s] for s in stats.get("disputed_stats") or [] if s in STAT_NAMES}
    if number("points") != 2 * number("field_goals_made") + number("three_points_made") + number("free_throws_made"):
        disputed.add("pts")
    return BoxLine(number("minutes"), number("points"), number("rebounds"), number("assists"),
                   number("field_goals_attempted"), number("free_throws_made"), number("personal_fouls"),
                   disputed=frozenset(disputed))


def look_back(past: list[tuple], seconds: float) -> tuple | None:
    """What we saw about ``seconds`` of game time ago, or None if we were not watching then."""
    now = past[-1][0]
    before = [p for p in past if p[0] <= now - seconds + 15]
    return before[-1] if before and now - before[-1][0] <= seconds + 60 else (past[0] if now <= seconds else None)


class KalshiFeed:
    """Reads all of one day's games in a single request per round."""

    def __init__(self, client: KalshiClient) -> None:
        self.client = client
        self._games: dict[str, dict] = {}  # Kalshi's id for the game -> our schedule row
        self._names: dict[str, str] = {}  # Kalshi's id for the player -> name_key
        self._past: dict[str, list[tuple[float, int, dict[str, int]]]] = {}  # game time, home lead, minutes

    def follow(self, games: list[dict]) -> None:
        """Look up Kalshi's id for each game. Games already found are not looked up again."""
        wanted = {g["game_id"] for g in games}
        self._games = {k: g for k, g in self._games.items() if g["game_id"] in wanted}
        known = {g["game_id"] for g in self._games.values()}
        for game in games:
            if game["game_id"] in known:
                continue
            day = date.fromisoformat(game["game_date"]).strftime("%y%b%d").upper()
            event = f"KXNBAGAME-{day}{game['away_abbr']}{game['home_abbr']}"
            found = self.client.get_json("/milestones", {"related_event_ticker": event, "limit": 5})["milestones"]
            found = [m for m in found if m["type"] == "basketball_game"]
            if found:
                self._games[found[0]["id"]] = game
            else:
                logger.warning("Kalshi has no live scores for %s", event)

    def learn_names(self, props: list[PropMarket]) -> None:
        """Box scores have ids only. The player markets say whose they are."""
        self._names.update({m.player_uuid: name_key(m.player_name) for m in props if m.player_uuid})

    def read(self) -> tuple[list[dict[str, Any]], dict[str, LiveGame]]:
        """Every game's score, and the box score of each game that has started."""
        if not self._games:
            return [], {}
        reply = self.client.get_json("/live_data/batch", {"milestone_ids": list(self._games), "include_player_stats": "true"})
        scores, states = [], {}
        for item in reply["live_datas"]:
            game, d = self._games.get(item["milestone_id"]), item["details"]
            if game is None:
                continue
            period, clock = int(d.get("period") or 0), d.get("period_remaining_time") or "0:00"
            status = 3 if d.get("status") in FINISHED or d.get("widget_status") == "finished" else 2 if period else 1
            home, away = int(d.get("home_points") or 0), int(d.get("away_points") or 0)
            quarter = f"Q{period}" if period <= 4 else f"OT{period - 4}"
            text = {1: "Not started", 2: "Halftime" if d.get("status") == "halftime" else f"{quarter} {clock}", 3: "Final"}[status]
            scores.append(dict(game_id=game["game_id"], status=status, text=text, home=game["home_abbr"], away=game["away_abbr"],
                               home_score=home, away_score=away))
            if status == 1 or (status == 2 and d.get("live_data_delayed")):
                continue  # Kalshi itself says these numbers are late
            now = elapsed_seconds(period, clock)
            players = {self._names[u]: read_line(s) for u, s in (d.get("player_stats") or {}).items() if u in self._names}
            players = {k: line for k, line in players.items() if line.minutes}
            past = self._past.setdefault(game["game_id"], [(0.0, 0, {})])
            past.append((now, home - away, {k: line.minutes for k, line in players.items()}))
            then = look_back(past, WATCH)
            if then is not None:
                for key, line in players.items():
                    line.gained = max(0, line.minutes - then[2].get(key, 0))
            then = look_back(past, RECENT)
            states[game["game_id"]] = LiveGame(now, home, away, home - away - then[1] if then else 0, players)
        return scores, states
