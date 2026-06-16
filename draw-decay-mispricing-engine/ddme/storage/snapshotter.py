"""Build Snapshot rows from point-in-time state (DESIGN.md S7, pseudocode 16b).

Pure function shared by the live snapshot loop and the backtest engine, so a
snapshot is constructed identically in both -- this is what gives live/backtest
parity. It assembles game state + market quote + model fair value into one row.
"""

from __future__ import annotations

from ddme.model.fair_value import fair_value
from ddme.models import (
    Contract,
    MarketQuote,
    MatchState,
    ModelParams,
    Snapshot,
)


def assess_quality(state: MatchState, quote: MarketQuote, max_spread: float) -> str:
    """Cheap data-quality flagging (DESIGN.md S7: load-bearing for filtering)."""
    if quote.bid <= 0 and quote.ask <= 0:
        return "NO_BOOK"
    if quote.spread > max_spread:
        return "WIDE_SPREAD"
    if quote.ask < quote.bid:
        return "CROSSED_BOOK"
    return "OK"


def build_snapshot(
    state: MatchState,
    quote: MarketQuote,
    ts: float,
    params: ModelParams,
    seconds_since_event: float = 1e9,
    embargo_s: float = 30.0,
    max_spread: float = 0.10,
    exch_ts: float | None = None,
) -> Snapshot:
    """Construct a single (event, contract) snapshot with model fair value attached.

    The model probability for `quote.contract` is computed and the residual
    (model_p - mid) recorded. Microstructure is NOT fed into the model.
    """
    probs = fair_value(state, params)
    model_p = probs.get(quote.contract)
    if model_p is None:  # defensive: keep failures deterministic, never None - float
        raise ValueError(f"model probability missing for contract {quote.contract}")
    return Snapshot(
        event_id=state.event_id,
        contract=quote.contract,
        snapshot_ts=ts,
        exch_ts=exch_ts,
        match_minute=state.minute,
        period=state.period,
        is_halftime=state.is_halftime,
        is_active_play=state.is_active_play,
        score_home=state.score_home,
        score_away=state.score_away,
        score_state=state.score_state,
        best_bid=quote.bid,
        best_ask=quote.ask,
        bid_size=quote.bid_size,
        ask_size=quote.ask_size,
        mid=quote.mid,
        spread=quote.spread,
        model_p=model_p,
        residual=model_p - quote.mid,
        model_version=probs.model_version,
        event_adjacent=seconds_since_event < embargo_s,
        data_quality=assess_quality(state, quote, max_spread),
    )
