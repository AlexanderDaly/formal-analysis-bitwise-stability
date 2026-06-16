"""Kalshi order-book YES/NO -> contract normalization (DESIGN.md S6)."""

from __future__ import annotations

from ddme.ingest.orderbook import KalshiOrderBook


def test_snapshot_best_bid_ask_conversion():
    ob = KalshiOrderBook("M")
    # YES bids up to 40c; NO bids up to 58c -> YES ask = 100-58 = 42c
    ob.apply_snapshot(yes_levels=[[38, 100], [40, 50]], no_levels=[[55, 200], [58, 30]])
    q = ob.to_quote("DRAW")
    assert q is not None
    assert abs(q.bid - 0.40) < 1e-9
    assert abs(q.ask - 0.42) < 1e-9
    # best ask size = size resting at the best NO level
    assert q.ask_size >= 30
    assert q.bid <= q.ask  # not crossed


def test_delta_add_and_remove_levels():
    ob = KalshiOrderBook("M")
    ob.apply_snapshot([[40, 50]], [[58, 30]])
    ob.apply_delta("yes", 41, 70)          # new better YES bid
    assert ob.best_yes_bid() == (41, 70)
    ob.apply_delta("yes", 41, -70)         # fully removed -> level drops out
    assert ob.best_yes_bid() == (40, 50)


def test_no_book_when_side_empty():
    ob = KalshiOrderBook("M")
    ob.apply_snapshot([[40, 50]], [])      # no asks available
    assert ob.to_quote("DRAW") is None


def test_depth_accumulates_top_levels():
    ob = KalshiOrderBook("M")
    ob.apply_snapshot([[40, 50], [39, 30], [38, 20]], [[58, 10], [59, 15]])
    q = ob.to_quote("DRAW", depth_levels=3)
    assert q.bid_size == 100   # 50+30+20
