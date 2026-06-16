"""Kalshi WebSocket transport (DESIGN.md S6).

Connects to the trade-api WS, authenticates, subscribes to orderbook_delta and
trade channels for the tracked market tickers, and yields parsed JSON messages.
`websockets` is imported lazily so the package imports without it.

Subscribe command shape:
  {"id": 1, "cmd": "subscribe",
   "params": {"channels": ["orderbook_delta", "trade"],
              "market_tickers": ["...HOME", "...DRAW", "...AWAY"]}}

Transport is intentionally separate from processing: feed the messages from
`stream()` into a CaptureSession (capture.py). That session is what the unit
tests exercise, with fake messages, no socket required.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import AsyncIterator

from ddme.ingest.kalshi_auth import KalshiSigner

DEFAULT_WS_URL = "wss://api.elections.kalshi.com/trade-api/ws/v2"
WS_PATH = "/trade-api/ws/v2"


@dataclass
class KalshiWebSocket:
    signer: KalshiSigner
    market_tickers: list[str]
    url: str = DEFAULT_WS_URL
    channels: tuple[str, ...] = ("orderbook_delta", "trade")
    _conn: object | None = field(default=None, repr=False)
    _msg_id: int = 1

    async def __aenter__(self) -> "KalshiWebSocket":
        import websockets  # lazy

        headers = self.signer.headers("GET", WS_PATH)
        self._conn = await websockets.connect(
            self.url, additional_headers=headers, max_size=None
        )
        await self._subscribe()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._conn is not None:
            await self._conn.close()

    async def _subscribe(self) -> None:
        cmd = {
            "id": self._msg_id,
            "cmd": "subscribe",
            "params": {
                "channels": list(self.channels),
                "market_tickers": self.market_tickers,
            },
        }
        self._msg_id += 1
        await self._conn.send(json.dumps(cmd))  # type: ignore[union-attr]

    async def stream(self) -> AsyncIterator[dict]:
        """Yield parsed messages until the socket closes."""
        assert self._conn is not None, "use `async with KalshiWebSocket(...)`"
        async for raw in self._conn:  # type: ignore[union-attr]
            try:
                yield json.loads(raw)
            except json.JSONDecodeError:
                continue
