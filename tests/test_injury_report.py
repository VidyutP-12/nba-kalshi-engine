"""Tests for the injury report. No network; the report text is made up in the real format."""

from datetime import datetime

import pandas as pd
import pytest

from nba_kalshi.data.injury_report import EASTERN, download_report, latest_report, parse_report, report_stamp
from nba_kalshi.features.builder import missing_teammates
from nba_kalshi.storage.db import connect, players_ruled_out, save_injury_report

PLAYERS = {1: "Michael Porter Jr.", 2: "Luka Dončić", 3: "Hansen Yang", 4: "Jalen Williams", 5: "Jaylin Williams",
           6: "P.J. Washington", 7: "Trayce Jackson-Davis", 8: "Healthy Player"}

TEXT = """Injury Report: 12/29/26 05:00 PM Page 1 of 2
Game Date Game Time Matchup Team Player Name Current Status Reason
12/29/2026 08:00 (ET) MIA@DAL Dallas Mavericks Washington, P.J. Out Injury/Illness - Left Finger
Sprain
Porter Jr., Michael Questionable Injury/Illness - Illness
Yang, Hansen Questionable G League - On Assignment
WilliamsJaylin,NotAPlayer Out Rest
MIL@OKC Oklahoma City Thunder Williams, Jalen Out Injury/Illness - Left Ankle; Surgery
Williams,JaylinAvailable -
12/30/2026 07:00 (ET) HOU@LAL Los Angeles Lakers Doncic, Luka Doubtful Injury/Illness - Quadriceps
Jackson-Davis, Trayce Out Injury/Illness - Ankle
Porter Jr, Michael Probable Injury/Illness - Illness
Houston Rockets NOT YET SUBMITTED
"""


def test_parse_report():
    found = {(r["player_id"], r["game_date"]): r["status"] for r in parse_report(TEXT, PLAYERS)}
    assert found == {
        (1, "2026-12-29"): "questionable",
        (1, "2026-12-30"): "probable",  # same player, next night
        (2, "2026-12-30"): "doubtful",
        (3, "2026-12-29"): "questionable",
        (4, "2026-12-29"): "out",
        (5, "2026-12-29"): "available",
        (6, "2026-12-29"): "out",
        (7, "2026-12-30"): "out",
    }


def test_report_stamp():
    assert report_stamp(datetime(2026, 12, 29, 17, 0)) == "2026-12-29_05_00PM"
    assert report_stamp(datetime(2026, 12, 29, 0, 15)) == "2026-12-29_12_15AM"


class FakeSite:
    """Only has the reports it is given."""

    def __init__(self, *stamps):
        self.stamps, self.calls = stamps, 0

    def __call__(self, url, **kwargs):
        self.calls += 1
        found = any(stamp in url for stamp in self.stamps)
        response = type("Response", (), {})()
        response.status_code = 200 if found else 403
        response.content = b"%PDF-fake"
        response.raise_for_status = lambda: None
        return response


def test_latest_report_steps_back_until_one_exists(tmp_path):
    site = FakeSite("2026-12-29_04_30PM")
    when, _ = latest_report(datetime(2026, 12, 29, 17, 7, tzinfo=EASTERN), tmp_path, site, sleep=lambda s: None)
    assert (when.hour, when.minute) == (16, 30)
    assert site.calls == 3  # 5:00, 4:45, 4:30


def test_downloaded_report_is_cached(tmp_path):
    site = FakeSite("2026-12-29_05_00PM")
    when = datetime(2026, 12, 29, 17, 0, tzinfo=EASTERN)
    download_report(when, tmp_path, site)
    download_report(when, tmp_path, site)
    assert site.calls == 1


def test_players_ruled_out_never_uses_later_news():
    conn = connect(":memory:")
    row = {"game_date": "2026-12-29", "player_id": 1, "player_name": "A"}
    save_injury_report(conn, "2026-12-29T12:00", [dict(row, status="questionable")])
    save_injury_report(conn, "2026-12-29T17:00", [dict(row, status="out")])
    assert players_ruled_out(conn, "2026-12-29", "2026-12-29T13:00") == set()
    assert players_ruled_out(conn, "2026-12-29", "2026-12-29T18:00") == {1}
    assert players_ruled_out(conn, "2026-12-29", "2026-12-28T18:00") is None


def test_missing_teammates_uses_the_report_when_there_is_one():
    df = pd.DataFrame(
        dict(season="2026-27", team_id=1, player_id=p, game_id=f"G{g}", game_date=f"2026-12-0{g}",
             minutes_season=30.0, pts_season=20.0, reb_season=5.0, ast_season=4.0)
        for g in (1, 2) for p in (10, 11)
    )
    from_report = missing_teammates(df, {"G2": {11}})  # listed out, although he then played
    assert from_report["missing_pts"].tolist() == [0, pytest.approx(20)]
    assert missing_teammates(df)["missing_pts"].tolist() == [0, 0]
