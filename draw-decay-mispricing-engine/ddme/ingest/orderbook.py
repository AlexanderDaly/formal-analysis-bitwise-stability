"""Kalshi L2 order book maintainer (DESIGN.md S6).

Kalshi quotes each market as a YES/NO book in integer cents (1..99). The book has
resting bids on both sides:
  - a YES bid at price p  = willingness to BUY  YES at p
  - a NO  bid at price p  = willingness to BUY  NO  at p = SELL YES at (100 - p)

So for the YES contract (which is how we price HOME/DRAW/AWAY):
  best YES bid  = highest YES bid price
  best YES ask  = 100 - (highest NO bid price)
  YES ask size  = size resting at that best NO level

Prices are converted to [0, 1] (divide by 100) when emitted as MarketQuote.
This module is pure: it consumes already-parsed snapshot/delta dicts.
"""

from __future__ import annotations

from ddme.models import MarketQuote

Contract = str


class KalshiOrderBook:
    """Top-of-book + depth for one market, from orderbook_snapshot/delta messages."""

    def __init__(self, market_ticker: str):
        self.market_ticker = market_ticker
        # price_cents -> resting size
        self.yes: dict[int, int] = {}
        self.no: dict[int, int] = {}

    # ---- mutation ----
    def apply_snapshot(self, yes_levels: list, no_levels: list) -> None:
        self.yes = {int(p): int(s) for p, s in yes_levels if int(s) > 0}
        self.no = {int(p): int(s) for p, s in no_levels if int(s) > 0}

    def apply_delta(self, side: str, price: int, delta: int) -> None:
        side = str(side).lower()
        if side not in ("yes", "no"):
            raise ValueError(f"orderbook delta side must be 'yes' or 'no', got {side!r}")
        book = self.yes if side == "yes" else self.no
        new = book.get(int(price), 0) + int(delta)
        if new <= 0:
            book.pop(int(price), None)
        else:
            book[int(price)] = new

    # ---- reads ----
    def best_yes_bid(self) -> tuple[int, int] | None:
        if not self.yes:
            return None
        p = max(self.yes)
        return p, self.yes[p]

    def best_yes_ask(self) -> tuple[int, int] | None:
        # best ask for YES is derived from the best NO bid
        if not self.no:
            return None
        p_no = max(self.no)
        return 100 - p_no, self.no[p_no]

    def _depth_cents(self, book: dict[int, int], best_price: int, levels: int, descending: bool) -> int:
        prices = sorted(book, reverse=descending)[:levels]
        return sum(book[p] for p in prices)

    def to_quote(self, contract: Contract, depth_levels: int = 3) -> MarketQuote | None:
        """Normalize to a MarketQuote in [0,1] for the YES contract.

        Returns None if either side of the book is empty (NO_BOOK).
        """
        bid = self.best_yes_bid()
        ask = self.best_yes_ask()
        if bid is None or ask is None:
            return None
        bid_px, bid_sz = bid
        ask_px, ask_sz = ask
        # cumulative top-N depth: YES bids descending, NO bids descending (=YES asks)
        bid_depth = self._depth_cents(self.yes, bid_px, depth_levels, descending=True)
        ask_depth = self._depth_cents(self.no, 100 - ask_px, depth_levels, descending=True)
        return MarketQuote(
            contract=contract,
            bid=bid_px / 100.0,
            ask=ask_px / 100.0,
            bid_size=float(bid_depth),
            ask_size=float(ask_depth),
        )
