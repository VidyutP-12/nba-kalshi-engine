"""Predict the rest of a player's game while it is being played.

Machine learning earns its place here. Before a game our simple model was as good as
decision trees. During one, minutes, fouls, the score and the clock all act on
each other (a star sits out the end of a blowout, but not of a close game), and trees learn that.

The trees are trained by scripts/train_live_model.py on four seasons of play-by-play and
saved as plain numbers in live_model.json. Using them needs only numpy, not LightGBM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nba_kalshi.models.distributions import prob_at_least

MODEL_FILE = Path(__file__).with_name("live_model.json")
REGULATION_MINUTES = 48
MIN_MINUTES = 10  # pregame expected minutes a player needs
SMALLEST = 0.02
WATCH = 120  # seconds of game time
FEATURES = (
    "minutes_left", "pregame", "pregame_left", "pregame_minutes", "minutes", "gained", "extra_minutes",
    "fouls", "lead", "abs_lead", "expected_margin", "above_expected", "so_far", "fga", "ftm",
)


def features(stat_so_far, pregame, pregame_minutes, minutes, gained, fouls, fga, ftm,
             lead, expected_margin, minutes_left) -> np.ndarray:
    """One row per player, in FEATURES order. ``lead`` and ``expected_margin`` are for his own team.

    ``minutes`` counts a started minute as a whole one, because Kalshi's live box score does.
    ``gained`` is how many of them came in the last WATCH seconds: 0 means he has been on the bench.
    """
    left = np.asarray(minutes_left, float)
    share = left / REGULATION_MINUTES
    columns = (
        left, pregame, np.maximum(pregame * share, SMALLEST), pregame_minutes, minutes, gained,
        minutes - pregame_minutes * (1 - share), fouls, lead, np.abs(lead), expected_margin,
        stat_so_far - pregame * minutes / np.maximum(pregame_minutes, 8), stat_so_far, fga, ftm,
    )
    return np.column_stack(np.broadcast_arrays(*(np.atleast_1d(np.asarray(c, float)) for c in columns)))


def flatten(tree: dict) -> dict[str, list]:
    """Turn one LightGBM tree into lists. A negative child -n means leaf n - 1."""
    out = {"feature": [], "threshold": [], "left": [], "right": [], "leaf": []}

    def visit(node: dict) -> int:
        if "leaf_value" in node:
            out["leaf"].append(round(node["leaf_value"], 6))
            return -len(out["leaf"])
        here = len(out["feature"])
        out["feature"].append(node["split_feature"])
        out["threshold"].append(node["threshold"])
        out["left"].append(0)
        out["right"].append(0)
        out["left"][here] = visit(node["left_child"])
        out["right"][here] = visit(node["right_child"])
        return here

    visit(tree)
    return out


@dataclass(frozen=True)
class LiveModel:
    trees: tuple[dict[str, np.ndarray], ...]
    spread: tuple[float, float, float]  # variance = a*m + b*m^2 + c*m*(share of game left)

    @classmethod
    def load_all(cls, path: Path = MODEL_FILE) -> dict[str, LiveModel]:
        saved = json.loads(path.read_text(encoding="utf-8"))
        return {stat: cls.from_saved(model) for stat, model in saved["models"].items()}

    @classmethod
    def from_saved(cls, model: dict) -> LiveModel:
        return cls(tuple({k: np.array(v) for k, v in tree.items()} for tree in model["trees"]), tuple(model["spread"]))

    def expected_rest(self, rows: np.ndarray) -> np.ndarray:
        """How much more of the stat each player gets from here."""
        total = np.zeros(len(rows))
        index = np.arange(len(rows))
        for tree in self.trees:
            if not len(tree["feature"]):  # a tree that never split
                total += tree["leaf"][0]
                continue
            node = np.zeros(len(rows), int)
            while (inside := node >= 0).any():
                at = node[inside]
                goes_left = rows[index[inside], tree["feature"][at]] <= tree["threshold"][at]
                node[inside] = np.where(goes_left, tree["left"][at], tree["right"][at])
            total += tree["leaf"][-node - 1]
        return np.maximum(rows[:, FEATURES.index("pregame_left")] * np.exp(total), SMALLEST)

    def prob_at_least(self, threshold: int, so_far: int, rest: float, minutes_left: float) -> float:
        """Chance that he finishes with at least ``threshold``."""
        needed = threshold - so_far
        if needed <= 0:
            return 1.0
        a, b, c = self.spread
        variance = a * rest + b * rest**2 + c * rest * minutes_left / REGULATION_MINUTES
        extra = variance - rest
        return prob_at_least(needed, rest, rest**2 / extra if extra > 1e-9 else None)
