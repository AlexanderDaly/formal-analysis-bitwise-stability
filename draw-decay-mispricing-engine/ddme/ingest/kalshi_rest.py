"""Thin Kalshi REST client (DESIGN.md S6).

Used to discover the three market tickers for a soccer event and to pull an
initial order-book snapshot. Network-dependent: `httpx` is imported lazily so the
package imports without it. Auth headers are built per-request by KalshiSigner.

Endpoints (trade-api/v2):
  GET /trade-api/v2/events/{event_ticker}
  GET /trade-api/v2/markets?event_ticker=...
  GET /trade-api/v2/markets/{ticker}/orderbook?depth=...
"""

from __future__ import annotations

from dataclasses import dataclass

from ddme.ingest.kalshi_auth import KalshiSigner

DEFAULT_BASE = "https://api.elections.kalshi.com"
API_PREFIX = "/trade-api/v2"


@dataclass
class KalshiREST:
    signer: KalshiSigner
    base_url: str = DEFAULT_BASE
    timeout_s: float = 10.0

    def _client(self):
        import httpx  # lazy: only needed for live use

        return httpx.Client(base_url=self.base_url, timeout=self.timeout_s)

    def _get(self, path: str, params: dict | None = None) -> dict:
        full_path = API_PREFIX + path
        headers = self.signer.headers("GET", full_path)
        with self._client() as c:
            r = c.get(full_path, params=params, headers=headers)
            r.raise_for_status()
            return r.json()

    def get_event(self, event_ticker: str) -> dict:
        return self._get(f"/events/{event_ticker}")

    def get_markets(self, event_ticker: str) -> list[dict]:
        data = self._get("/markets", params={"event_ticker": event_ticker})
        return data.get("markets", [])

    def get_orderbook(self, ticker: str, depth: int = 10) -> dict:
        return self._get(f"/markets/{ticker}/orderbook", params={"depth": depth})
