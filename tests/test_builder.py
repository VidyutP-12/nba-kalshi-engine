"""Tests for the feature table, on a small made-up league."""

import pandas as pd
import pytest

from nba_kalshi.features.builder import STATS, add_upcoming_games, build_features

RESULTS = ["pts", "reb", "ast", "minutes", "fga", "fta", "win"]  # what happened in the game itself


def make_league(games: int = 24) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two teams, three players each, playing each other every other day."""
    players, teams = [], []
    for g in range(games):
        date = str((pd.Timestamp("2026-10-21") + pd.Timedelta(days=2 * g)).date())
        base = dict(season="2026-27", game_id=f"G{g:03d}", game_date=date)
        for team in (1, 2):
            teams.append(
                dict(base, team_id=team, minutes=240.0, pts=100 + 5 * team + g % 3, reb=40 + g % 5, ast=25 + g % 4,
                     fga=85 + g % 4, fta=20, oreb=10, tov=12 + team)
            )
            for slot in range(3):
                players.append(
                    dict(base, player_id=10 * team + slot, team_id=team, is_home=int(team == 1), win=1,
                         minutes=30.0 + slot, pts=10 + 5 * slot + g % 7, reb=5 + g % 3, ast=4 + g % 2,
                         fga=8 + 3 * slot + g % 5, fta=2 + g % 3)
                )
    return pd.DataFrame(players), pd.DataFrame(teams)


@pytest.fixture
def league():
    return make_league()


def one_player(features: pd.DataFrame, player_id: int) -> pd.DataFrame:
    return features[features["player_id"] == player_id].reset_index(drop=True)


def test_one_row_per_player_game(league):
    assert len(build_features(*league)) == len(league[0])


def test_changing_a_game_never_changes_rows_up_to_it(league):
    """The leakage test: rewrite game 15 onward and compare every earlier feature."""
    players, teams = league
    before = build_features(players, teams)
    cutoff = "G015"
    players, teams = players.copy(), teams.copy()
    players.loc[players["game_id"] >= cutoff, [*STATS, "minutes", "fga", "fta"]] = 48
    teams.loc[teams["game_id"] >= cutoff, ["pts", "reb", "ast", "fga", "tov"]] = 200
    after = build_features(players, teams)

    # Game 15 itself is included: its features may not see its own result.
    known = before["game_id"] <= cutoff
    inputs = [c for c in before.columns if c not in RESULTS]
    pd.testing.assert_frame_equal(before.loc[known, inputs], after.loc[known, inputs])
    # And the change does reach later rows, so this test can actually fail.
    assert not before.loc[~known, "pts_season"].equals(after.loc[~known, "pts_season"])


def test_averages_match_hand_calculation(league):
    row = one_player(build_features(*league), 10).loc[5]  # points so far: 10, 11, 12, 13, 14
    assert row["pts_season"] == pytest.approx(12.0)
    assert row["pts_last5"] == pytest.approx(12.0)
    assert row["games_before"] == 5


def test_first_game_has_no_history(league):
    row = one_player(build_features(*league), 10).loc[0]
    assert pd.isna(row["pts_season"])
    assert pd.isna(row["rest_days"])


def test_rest_days(league):
    row = one_player(build_features(*league), 10).loc[3]
    assert row["rest_days"] == 2
    assert row["back_to_back"] == 0


def test_defense_points_the_right_way(league):
    # Team 2 scores more, so team 1's defense is the worse one (above 1).
    features = build_features(*league)
    assert one_player(features, 20).loc[10, "opp_def"] > 1  # team 2 faces team 1's defense
    assert one_player(features, 10).loc[10, "opp_def"] < 1


def test_missing_teammate_is_counted_only_when_out(league):
    players, teams = league
    players = players[~((players["player_id"] == 12) & (players["game_id"] == "G010"))]
    features = one_player(build_features(players, teams), 10)
    assert features.loc[9, "missing_pts"] == 0
    assert features.loc[10, "missing_pts"] == pytest.approx(23, abs=2)  # his average so far
    assert features.loc[11, "missing_pts"] == 0


def test_upcoming_game_gets_the_same_features_as_once_it_is_played(league):
    """Hide the last game, add it back as 'upcoming', and compare with the real thing."""
    players, teams = (t.copy() for t in league)
    names = {1: "AAA", 2: "BBB"}
    for t in (players, teams):
        t["team_abbr"] = t["team_id"].map(names)
        t["opponent_abbr"] = t["team_id"].map({1: "BBB", 2: "AAA"})
    players["player_name"] = players["player_id"].astype(str)
    last = players["game_id"].max()
    game = dict(game_id=last, season="2026-27", game_date=players["game_date"].max(), home_abbr="AAA", away_abbr="BBB")

    real = build_features(players, teams)
    upcoming = build_features(
        *add_upcoming_games(players[players["game_id"] < last], teams[teams["game_id"] < last], [game]))
    features = [c for c in real if c not in league[0].columns and c not in ("team_abbr", "opponent_abbr", "player_name")]
    pick = lambda t: t[t["game_id"] == last].sort_values("player_id")[["player_id", "is_home", *features]].reset_index(drop=True)
    assert len(pick(upcoming)) == 6
    pd.testing.assert_frame_equal(pick(upcoming), pick(real), check_dtype=False)


def test_extra_missing_compares_with_recent_games(league):
    """A teammate who sits out is news at first, and less so as his absence continues."""
    players, teams = league
    out = (players["player_id"] == 12) & (players["game_id"] >= "G015")
    row = one_player(build_features(players[~out], teams), 10)
    assert row.loc[14, "extra_missing_pts"] == 0
    assert row.loc[15, "extra_missing_pts"] > 15
    assert 0 < row.loc[20, "extra_missing_pts"] < row.loc[15, "extra_missing_pts"]


def test_last_season_pull_fades_and_ignores_newcomers(league):
    players, teams = league
    old_players, old_teams = players[players["player_id"] != 12].copy(), teams.copy()
    for t in (old_players, old_teams):
        t["season"], t["game_id"] = "2025-26", "OLD" + t["game_id"]
        t["game_date"] = t["game_date"].str.replace("2026", "2025")
    old_players["pts"] += 10
    features = build_features(pd.concat([old_players, players]), pd.concat([old_teams, teams]))
    row = one_player(features[features["season"] == "2026-27"], 10)
    pull = row["pts_last_season_pull"]
    assert pull[1] > 5 and pull[1] > pull[10] > pull[23] > 0
    newcomer = one_player(features[features["season"] == "2026-27"], 12)
    assert (newcomer["pts_last_season_pull"] == 0).all()
