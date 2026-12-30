"""Tests for the Kalshi client, market parser and snapshot storage. No network.

The fixture holds two *synthetic* pages of /markets responses in Kalshi's
real format, including one malformed market the parser must skip.
"""

import json
from datetime import date
from pathlib import Path

import pytest
import requests

from nba_kalshi.markets.kalshi_client import KalshiClient
from nba_kalshi.markets.parsing import parse_event_ticker, parse_market, player_from_title, threshold_from_strike
from nba_kalshi.storage.db import connect, insert_market_snapshots

FIXTURE = Path(__file__).parent / "fixtures" / "kalshi_markets_sample.json"


@pytest.fixture
def pages() -> list[dict]:
    return json.loads(FIXTURE.read_text())["pages"]


class FakeResponse:
    def __init__(self, payload: dict | None = None, status: int = 200):
        self.payload = payload
        self.status = status

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise requests.HTTPError(f"HTTP {self.status}")

    def json(self) -> dict:
        return self.payload


class FakeHttp:
    """Replays a list of responses in order and records the params it was called with."""

    def __init__(self, responses: list[FakeResponse]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, url, params=None, timeout=None):
        self.calls.append(params or {})
        return self.responses.pop(0)


def make_client(http: FakeHttp) -> KalshiClient:
    return KalshiClient(http_get=http, sleep=lambda s: None)


class TestClient:
    def test_follows_pagination_cursor(self, pages):
        http = FakeHttp([FakeResponse(pages[0]), FakeResponse(pages[1])])
        markets = make_client(http).get_markets("KXNBAPTS")
        assert len(markets) == 4
        assert "cursor" not in http.calls[0]
        assert http.calls[1]["cursor"] == "PAGE2"

    def test_retries_server_error(self, pages):
        http = FakeHttp([FakeResponse(status=503), FakeResponse(pages[1])])
        markets = make_client(http).get_markets("KXNBAPTS")
        assert len(markets) == 2

    def test_raises_after_max_attempts(self):
        http = FakeHttp([FakeResponse(status=503)] * 3)
        with pytest.raises(requests.HTTPError):
            make_client(http).get_markets("KXNBAPTS")


class TestParsing:
    @pytest.mark.parametrize(
        ("strike_type", "floor", "expected"),
        [("greater", 44.5, 45), ("greater", 44.0, 45), ("greater_or_equal", 45.0, 45)],
    )
    def test_threshold(self, strike_type, floor, expected):
        assert threshold_from_strike(strike_type, floor) == expected

    def test_unknown_strike_type_raises(self):
        with pytest.raises(ValueError):
            threshold_from_strike("between", 10.0)

    def test_player_from_title(self):
        assert player_from_title("Cooper Flagg: 45+ points") == "Cooper Flagg"

    def test_parse_market_fields(self, pages):
        market = parse_market(pages[0]["markets"][0])
        assert market is not None
        assert market.player_name == "Player A"
        assert market.stat == "pts"
        assert market.threshold == 25
        assert market.yes_ask == pytest.approx(0.51)
        assert market.spread == pytest.approx(0.03)

    def test_zero_and_one_dollar_prices_mean_no_quote(self, pages):
        market = parse_market(pages[0]["markets"][1])
        assert market.yes_bid is None   # $0.00 bid = nobody bidding
        assert market.no_ask is None    # $1.00 ask = nothing for sale
        assert market.spread is None

    def test_malformed_market_is_skipped(self, pages):
        assert parse_market(pages[1]["markets"][1]) is None

    def test_unmodeled_series_is_skipped(self, pages):
        raw = dict(pages[0]["markets"][0], event_ticker="KXNBASTL-26DEC19AAABBB")
        assert parse_market(raw) is None


class TestSnapshotStorage:
    def test_insert_and_ignore_duplicates(self, pages):
        conn = connect(":memory:")
        markets = [parse_market(r) for r in pages[0]["markets"]]
        insert_market_snapshots(conn, "2026-12-21T18:00:00+00:00", markets)
        insert_market_snapshots(conn, "2026-12-21T18:00:00+00:00", markets)  # same snapshot again
        insert_market_snapshots(conn, "2026-12-21T19:00:00+00:00", markets)  # a later snapshot
        count = conn.execute("SELECT COUNT(*) FROM kalshi_market_snapshots").fetchone()[0]
        assert count == 4  # 2 markets x 2 distinct snapshot times

class TestParseEventTicker:
    def test_normal_ticker(self):
        result = parse_event_ticker("KXNBAPTS-26DEC19CHIDAL")
        assert result == (date(2026, 12, 19), "CHI", "DAL")

    def test_bad_ticker_raises(self):
        with pytest.raises(ValueError):
            parse_event_ticker("NOTATICKER")