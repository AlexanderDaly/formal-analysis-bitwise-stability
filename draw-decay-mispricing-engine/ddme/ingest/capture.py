"""Capture session: parsed Kalshi messages + game state -> event log.

This is the processing core, deliberately free of any network code so it can be
unit-tested by feeding it a list of fake messages. It:
  - maintains one KalshiOrderBook per tracked market ticker;
  - on each book update, writes a normalized `book` event for the mapped contract;
  - emits `game_state` events on a cadence (and computes the discrete_event flag
    by diffing successive states), so the model has a point-in-time clock/score;
  - optionally records `trade` events;
  - writes a terminal `settlement` event.

The emitted event log is byte-compatible with the backtest engine (S8), giving
live/backtest parity: a captured match replays through the exact same code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ddme.eventlog.writer import EventLogWriter
from ddme.ingest.game_state import GameStateProvider
from ddme.ingest.orderbook import KalshiOrderBook


@dataclass
class CaptureSession:
    writer: EventLogWriter
    contract_by_ticker: dict[str, str]   # market_ticker -> 'HOME'|'DRAW'|'AWAY'
    game_state: GameStateProvider
    game_state_cadence_s: float = 7.0

    books: dict[str, KalshiOrderBook] = field(default_factory=dict)
    _last_gs_ts: float = field(default=float("-inf"))
    _last_gs_key: tuple | None = field(default=None)

    def __post_init__(self) -> None:
        for ticker in self.contract_by_ticker:
            self.books[ticker] = KalshiOrderBook(ticker)

    # ---- market messages ----
    def handle_message(self, msg: dict, ts: float) -> None:
        """Dispatch one parsed Kalshi WS message."""
        mtype = msg.get("type")
        body = msg.get("msg", {})
        ticker = body.get("market_ticker")

        if mtype == "orderbook_snapshot" and ticker in self.books:
            self.books[ticker].apply_snapshot(body.get("yes", []), body.get("no", []))
            self._emit_book(ticker, ts)
        elif mtype == "orderbook_delta" and ticker in self.books:
            self.books[ticker].apply_delta(
                side=body["side"], price=int(body["price"]), delta=int(body["delta"])
            )
            self._emit_book(ticker, ts)
        elif mtype == "trade" and ticker in self.books:
            self.writer.append(ts, "trade", {
                "contract": self.contract_by_ticker[ticker],
                "price": body.get("yes_price"),
                "count": body.get("count"),
                "taker_side": body.get("taker_side"),
            }, exch_ts=body.get("ts"))
        # ignore subscribed/ok/error/ping here (handled by transport layer)

    def _emit_book(self, ticker: str, ts: float) -> None:
        contract = self.contract_by_ticker[ticker]
        quote = self.books[ticker].to_quote(contract)
        if quote is None:
            self.writer.append(ts, "book", {
                "contract": contract, "bid": 0.0, "ask": 0.0,
                "bid_size": 0.0, "ask_size": 0.0,
            })
            return
        self.writer.append(ts, "book", {
            "contract": contract,
            "bid": quote.bid, "ask": quote.ask,
            "bid_size": quote.bid_size, "ask_size": quote.ask_size,
        })

    # ---- game state ----
    def maybe_emit_game_state(self, ts: float, force: bool = False) -> None:
        if not force and ts - self._last_gs_ts < self.game_state_cadence_s:
            return
        gs = self.game_state.snapshot()
        key = (gs["score_home"], gs["score_away"], gs.get("red_home", 0),
               gs.get("red_away", 0), gs["period"])
        gs = dict(gs)
        gs["discrete_event"] = self._last_gs_key is not None and key != self._last_gs_key
        self._last_gs_key = key
        self._last_gs_ts = ts
        self.writer.append(ts, "game_state", gs)

    # ---- settlement ----
    def settle(self, outcome: str, ts: float) -> None:
        self.writer.append(ts, "settlement", {"outcome": outcome})
