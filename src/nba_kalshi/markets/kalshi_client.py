"""Minimal read-only client for Kalshi's public REST API.

Only public market-data endpoints are used, so no API key is needed.
This client has NO methods that place or cancel orders, by design: the
project is recommendation-only.

Pagination
    ``GET /markets`` returns at most ``limit`` markets plus a ``cursor``.
    If the cursor is non-empty, there are more results: call again with
    ``cursor=<that value>`` until it comes back empty.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from typing import Any

import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://external-api.kalshi.com/trade-api/v2"

# Series we currently model. Later: KXNBA3PT, KXNBASTL, KXNBABLK, KXNBAPRA, ...
NBA_PROP_SERIES: dict[str, str] = {
    "KXNBAPTS": "pts",
    "KXNBAREB": "reb",
    "KXNBAAST": "ast",
}


class KalshiClient:
    """Read-only access to Kalshi market data.

    Args:
        base_url: API root. Kalshi also runs a demo environment.
        delay_seconds: pause before each request (be polite; stay far under rate limits).
        http_get: function with the same signature as ``requests.get``.
            Tests pass a fake here so no real network calls are made.
    """

    def __init__(
        self,
        base_url: str = BASE_URL,
        delay_seconds: float = 0.2,
        http_get: Callable[..., Any] = requests.get,
        max_attempts: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.delay_seconds = delay_seconds
        self._http_get = http_get
        self.max_attempts = max_attempts
        self._sleep = sleep

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET a JSON endpoint with retries and exponential backoff."""
        url = f"{self.base_url}{path}"
        for attempt in range(1, self.max_attempts + 1):
            self._sleep(self.delay_seconds)
            try:
                response = self._http_get(url, params=params, timeout=30)
                response.raise_for_status()
                return response.json()
            except requests.RequestException as exc:
                if attempt == self.max_attempts:
                    logger.error("GET %s failed after %d attempts: %s", path, attempt, exc)
                    raise
                backoff = 2**attempt
                logger.warning("GET %s failed (%s); retrying in %d s", path, exc, backoff)
                self._sleep(backoff)
        raise AssertionError("unreachable")

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Any other public endpoint, such as live scores."""
        return self._get(path, params)

    def iter_markets(self, series_ticker: str, status: str = "open") -> Iterator[dict[str, Any]]:
        """Yield every market in a series, following the pagination cursor.

        This is a *generator* (it uses ``yield``): it hands back markets one
        at a time and only fetches the next page when you ask for more.
        """
        cursor = ""
        while True:
            params: dict[str, Any] = {"series_ticker": series_ticker, "status": status, "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            page = self._get("/markets", params)
            yield from page.get("markets", [])
            cursor = page.get("cursor") or ""
            if not cursor:
                return

    def get_markets(self, series_ticker: str, status: str = "open") -> list[dict[str, Any]]:
        """All markets in a series as a list."""
        markets = list(self.iter_markets(series_ticker, status))
        logger.info("Fetched %d %s markets for %s", len(markets), status, series_ticker)
        return markets
