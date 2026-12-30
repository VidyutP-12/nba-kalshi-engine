"""Follow a game play by play, and know every player's numbers at any moment.

The NBA's live feed and the old games we learn from use the same event format. This
one class reads both, so the model sees exactly the same numbers live as it did in training.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

QUARTER, OVERTIME, REGULATION = 720, 300, 2880  # seconds
RECENT = 360  # "lately" means the last 6 minutes of game time
POINTS = {"2pt": 2, "3pt": 3, "freethrow": 1}
_CLOCK = re.compile(r"PT(\d+)M([\d.]+)S")


def elapsed_seconds(period: int, clock: str) -> float:
    """Game time played so far: (2, 'PT06M00.00S') -> 1080 seconds."""
    match = _CLOCK.fullmatch(clock)
    if not match:
        raise ValueError(f"Cannot read game clock {clock!r}")
    left = int(match[1]) * 60 + float(match[2])
    if period <= 4:
        return period * QUARTER - left
    return REGULATION + (period - 4) * OVERTIME - left


@dataclass
class PlayerLine:
    team_id: int = 0
    seconds: float = 0.0  # finished stints only; see Game.seconds_played
    since: float | None = None  # when he last came on, or None if he is on the bench
    pts: int = 0
    reb: int = 0
    ast: int = 0
    fga: int = 0
    fta: int = 0
    fouls: int = 0
    scoring: list[tuple[float, int]] = field(default_factory=list)  # (when, points)


class Game:
    """Feed it events in order. ``players`` and the score are then always up to date."""

    def __init__(self) -> None:
        self.players: dict[int, PlayerLine] = {}
        self.now = 0.0
        self.home = self.away = 0
        self.scores: list[tuple[float, int]] = [(0.0, 0)]  # (when, home lead)

    def seconds_played(self, player: PlayerLine) -> float:
        return player.seconds + (self.now - player.since if player.since is not None else 0.0)

    def recent_points(self, player: PlayerLine) -> int:
        return sum(points for when, points in player.scoring if when > self.now - RECENT)

    def recent_lead_change(self) -> int:
        """How much the home team has gained in the last 6 minutes of game time."""
        before = [lead for when, lead in self.scores if when <= self.now - RECENT]
        return self.home - self.away - (before[-1] if before else 0)

    def apply(self, event: dict[str, Any]) -> None:
        self.now = max(self.now, elapsed_seconds(int(event["period"]), event["clock"]))
        kind, person = event["actionType"], int(event.get("personId") or 0)
        home, away = int(event.get("scoreHome") or 0), int(event.get("scoreAway") or 0)
        if (home, away) != (self.home, self.away):
            self.home, self.away = home, away
            self.scores.append((self.now, home - away))
        if not person or kind == "ejection" or (kind == "foul" and event.get("subType") == "technical"):
            return  # team events, and things that can happen on the bench
        player = self.players.get(person)
        if player is None:
            player = self.players[person] = PlayerLine(int(event.get("teamId") or 0))
            if not (kind == "substitution" and event["subType"] == "in"):
                player.since = 0.0  # seen before ever coming on, so he started
        if kind == "substitution":
            if event["subType"] == "in":
                player.since = self.now
            elif player.since is not None:
                player.seconds += self.now - player.since
                player.since = None
        elif kind in POINTS:
            player.fta += kind == "freethrow"
            player.fga += kind != "freethrow"
            if event.get("shotResult") == "Made":
                player.pts += POINTS[kind]
                player.scoring.append((self.now, POINTS[kind]))
                helper = int(event.get("assistPersonId") or 0)
                if helper:
                    self.players.setdefault(helper, PlayerLine(player.team_id, since=0.0)).ast += 1
        elif kind == "rebound":
            player.reb += 1
        elif kind == "foul":
            player.fouls += 1


def replay(events: Iterable[dict[str, Any]], checkpoints: Iterable[float]) -> Iterator[tuple[float, Game]]:
    """Play a finished game back, pausing at each checkpoint (seconds of game time).

    The game yielded is the same object every time, so read what you need before moving on.
    A starter who does nothing at all before a checkpoint is not in it yet.
    """
    game, waiting = Game(), sorted(checkpoints)
    for event in events:
        when = elapsed_seconds(int(event["period"]), event["clock"])
        while waiting and when > waiting[0]:
            game.now = waiting.pop(0)
            yield game.now, game
        game.apply(event)
    yield game.now, game
