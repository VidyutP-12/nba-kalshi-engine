"""Train the in-game model on old play-by-play and save it as live_model.json.

You do not need to run this: the trained model is in the repository. To redo it:
    python -m pip install -r requirements-ml.txt
    git clone --depth 1 https://github.com/shufinskiy/nba_data      (Apache 2.0 licence, large)
    unpack datasets/cdnnba_2022 ... cdnnba_2025.tar.xz into one folder
    python scripts/train_live_model.py that_folder

It first trains on all but the last season and reports how it does on that one.
Then it trains on everything and saves.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from nba_kalshi.config import load_settings
from nba_kalshi.data.play_by_play import REGULATION, replay
from nba_kalshi.features.builder import STATS, build_features, load_tables
from nba_kalshi.features.minutes import expected_minutes
from nba_kalshi.models import live_model
from nba_kalshi.models.live_model import FEATURES, MIN_MINUTES, WATCH, LiveModel, features, flatten
from nba_kalshi.models.stat_model import StatModel
from nba_kalshi.models.win_model import rate_teams
from nba_kalshi.storage.db import connect

CHECKPOINTS = [*range(180, REGULATION, 180), 2760]  # every 3 minutes, and 2 minutes before the end
EVENT_COLUMNS = ["orderNumber", "clock", "period", "actionType", "subType", "personId", "scoreHome", "scoreAway",
                 "teamId", "shotResult", "assistPersonId", "gameId"]
PARAMS = dict(objective="poisson", num_leaves=24, min_data_in_leaf=500, learning_rate=0.1,
              feature_fraction=0.8, seed=0, verbosity=-1)
TREES = 200


PAUSES = sorted({*CHECKPOINTS, *(c - WATCH for c in CHECKPOINTS)})


def read_season(path: Path) -> pd.DataFrame:
    """Every player's numbers at every checkpoint of every game in one season."""
    events = pd.read_csv(path, usecols=EVENT_COLUMNS, low_memory=False).sort_values(["gameId", "orderNumber"], kind="stable")
    for column in ("personId", "teamId", "assistPersonId", "scoreHome", "scoreAway"):
        events[column] = pd.to_numeric(events[column], errors="coerce").fillna(0).astype(int)
    rows = []
    for game_id, game_events in events.groupby("gameId", sort=False):
        earlier = {}
        for now, game in replay(game_events.to_dict("records"), PAUSES):
            minutes = {k: math.ceil(game.seconds_played(p) / 60) for k, p in game.players.items()}
            earlier[now] = minutes
            if now not in CHECKPOINTS:
                continue
            before = earlier.get(now - WATCH, {})
            for player_id, p in game.players.items():
                rows.append((f"{game_id:010d}", now, player_id, game.home - game.away, minutes[player_id], minutes[player_id] - before.get(player_id, 0),
                             p.pts, p.reb, p.ast, p.fga, p.ftm, p.fouls))
    return pd.DataFrame(rows, columns=["game_id", "now", "player_id", "home_lead", "minutes_now", "now_gained", "now_pts",
                                       "now_reb", "now_ast", "now_fga", "now_ftm", "now_fouls"])


def pregame_table(conn) -> pd.DataFrame:
    """What we would have said before each game, plus what then happened."""
    players, teams = load_tables(conn)
    table = build_features(players, teams)
    table["year"] = table["season"].str[:4].astype(int)
    first = table["year"].min()
    for year in table["year"].unique():
        here = table["year"] == year
        # The first season has nothing before it, so it is fitted on itself. It is only used for training.
        train = table[table["year"].between(year - 2, year - 1) if year > first else here]
        for stat in STATS:
            table.loc[here, f"pre_{stat}"] = StatModel.fit(stat, train).predict_mean(table[here])
        table.loc[here, "pre_minutes"] = expected_minutes(train, table[here])
    table["home_margin"] = table["game_id"].map(rate_teams(teams)[1])
    return table


def model_input(data: pd.DataFrame, stat: str) -> np.ndarray:
    side = np.where(data["is_home"] == 1, 1, -1)
    return features(*(data[c].to_numpy(float) for c in (
        f"now_{stat}", f"pre_{stat}", "pre_minutes", "minutes_now", "now_gained", "now_fouls", "now_fga", "now_ftm")),
        side * data["home_lead"].to_numpy(float), side * data["home_margin"].to_numpy(float),
        (REGULATION - data["now"].to_numpy(float)) / 60)


def rest_of(data: pd.DataFrame, stat: str) -> np.ndarray:
    return (data[stat] - data[f"now_{stat}"]).clip(lower=0).to_numpy(float)


def fit(data: pd.DataFrame, stat: str, spread: list[float]) -> dict:
    import lightgbm

    x = model_input(data, stat)
    start = np.log(x[:, FEATURES.index("pregame_left")])
    booster = lightgbm.train(PARAMS, lightgbm.Dataset(x, rest_of(data, stat), init_score=start), TREES)
    trees = [flatten(tree["tree_structure"]) for tree in booster.dump_model()["tree_info"]]
    return {"spread": spread, "trees": trees}


def fit_spread(model: LiveModel, data: pd.DataFrame, stat: str) -> list[float]:
    """How far results land from the prediction, on games the model has not seen."""
    x = model_input(data, stat)
    mean, share = model.expected_rest(x), x[:, 0] / 48
    weight = 1 / np.maximum(mean, 0.3)
    columns = np.column_stack([mean, mean**2, mean * share]) * weight[:, None]
    return [round(float(v), 4) for v in np.linalg.lstsq(columns, (rest_of(data, stat) - mean) ** 2 * weight, rcond=None)[0]]


def deviance(actual: np.ndarray, mean: np.ndarray) -> float:
    return float(2 * np.mean(np.where(actual > 0, actual * np.log(np.maximum(actual, 1) / mean), 0) - (actual - mean)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    files = sorted(parser.parse_args().folder.rglob("cdnnba_20*.csv"))
    with ProcessPoolExecutor(4) as pool:
        moments = pd.concat(pool.map(read_season, files))
    pregame = pregame_table(connect(load_settings().db_path))
    data = pregame.merge(moments, on=["game_id", "player_id"])
    data = data.dropna(subset=["pre_minutes", "home_margin", *(f"pre_{s}" for s in STATS)])
    data = data[data["pre_minutes"] >= MIN_MINUTES]
    last = data["year"].max()
    print(f"{len(data):,} moments from {data['game_id'].nunique():,} games")

    saved = {}
    for stat in STATS:
        spread = fit_spread(LiveModel.from_saved(fit(data[data["year"] < last - 1], stat, [1, 0, 0])), data[data["year"] == last - 1], stat)
        test = data[data["year"] == last]
        check = LiveModel.from_saved(fit(data[data["year"] < last], stat, spread))
        x, actual = model_input(test, stat), rest_of(test, stat)
        print(f"{stat}: error on {last}-{last - 1999}: pregame average x time left {deviance(actual, x[:, 2]):.4f}, "
              f"this model {deviance(actual, check.expected_rest(x)):.4f}")
        saved[stat] = fit(data, stat, spread)
    live_model.MODEL_FILE.write_text(json.dumps({"features": FEATURES, "models": saved}, separators=(",", ":")), encoding="utf-8")
    print(f"Saved {live_model.MODEL_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
