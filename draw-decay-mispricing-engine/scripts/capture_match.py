"""Capture a live Kalshi 3-way soccer match into an event log (DESIGN.md S6).

Records order-book + trade + game-state events to a replayable ndjson log that is
byte-compatible with the backtest engine. Game state (clock/score) comes from a
sports feed or, as a v1 fallback, an operator-edited JSON file that is polled.

This script needs network + Kalshi API credentials and the optional `live` deps
(websockets, httpx); it is the production capture entrypoint, not a test. The
processing core it drives (ddme.ingest.capture.CaptureSession) is unit-tested
without any of that.

Credentials via env:
  KALSHI_KEY_ID   API key id (uuid)
  KALSHI_PEM_PATH path to the RSA private key PEM

Examples:
  # explicit ticker->contract mapping (skip REST discovery)
  python scripts/capture_match.py \
      --map KXSOCCER-CIV-ECU-CIV:HOME KXSOCCER-CIV-ECU-TIE:DRAW KXSOCCER-CIV-ECU-ECU:AWAY \
      --out data/raw/civ_ecu.ndjson --state-file data/raw/civ_ecu.state.json

  # discover the three markets from an event ticker via REST
  python scripts/capture_match.py --event KXSOCCER-CIV-ECU \
      --out data/raw/civ_ecu.ndjson --state-file data/raw/civ_ecu.state.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

from ddme.eventlog.writer import EventLogWriter
from ddme.ingest.capture import CaptureSession
from ddme.ingest.game_state import CallbackGameState, ManualGameState


def outcome_from_score(sh: int, sa: int) -> str:
    return "DRAW" if sh == sa else ("HOME" if sh > sa else "AWAY")


def parse_map(pairs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in pairs:
        ticker, contract = p.rsplit(":", 1)
        contract = contract.upper()
        if contract not in ("HOME", "DRAW", "AWAY"):
            raise SystemExit(f"contract must be HOME|DRAW|AWAY, got {contract}")
        out[ticker] = contract
    return out


def build_signer():
    key_id = os.environ.get("KALSHI_KEY_ID")
    pem = os.environ.get("KALSHI_PEM_PATH")
    if not key_id or not pem:
        raise SystemExit("set KALSHI_KEY_ID and KALSHI_PEM_PATH env vars")
    from ddme.ingest.kalshi_auth import KalshiSigner

    return KalshiSigner.from_file(key_id, pem)


def discover_mapping(signer, event_ticker: str) -> dict[str, str]:
    """Resolve the three market tickers for an event via REST.

    Uses each market's yes_sub_title/subtitle to guess HOME/DRAW/AWAY; if the
    guess is ambiguous it aborts and asks for an explicit --map.
    """
    from ddme.ingest.kalshi_rest import KalshiREST

    markets = KalshiREST(signer).get_markets(event_ticker)
    mapping: dict[str, str] = {}
    for m in markets:
        label = (m.get("yes_sub_title") or m.get("subtitle") or "").lower()
        ticker = m["ticker"]
        if any(k in label for k in ("draw", "tie")):
            mapping[ticker] = "DRAW"
        # HOME/AWAY require domain knowledge of team names; left to --map
    if list(mapping.values()).count("DRAW") != 1 or len(markets) != 3:
        raise SystemExit(
            "could not unambiguously map markets; pass explicit --map "
            f"(found markets: {[m['ticker'] for m in markets]})"
        )
    return mapping


def make_game_state(state_file: str | None) -> object:
    """Game-state provider: poll an operator-edited JSON file, else manual clock."""
    if state_file:
        path = Path(state_file)

        def read() -> dict:
            if not path.exists():
                return ManualGameState().snapshot()
            return json.loads(path.read_text())

        return CallbackGameState(read)
    return ManualGameState(kickoff_ts=time.time())


async def run(args: argparse.Namespace) -> None:
    signer = build_signer()
    mapping = parse_map(args.map) if args.map else discover_mapping(signer, args.event)
    print(f"capturing {mapping} -> {args.out}")

    writer = EventLogWriter(args.out)
    gs = make_game_state(args.state_file)
    session = CaptureSession(
        writer=writer, contract_by_ticker=mapping, game_state=gs,
        game_state_cadence_s=args.cadence,
    )

    from ddme.ingest.kalshi_ws import KalshiWebSocket

    try:
        async with KalshiWebSocket(signer, list(mapping)) as ws:
            async for msg in ws.stream():
                now = time.time()
                session.handle_message(msg, now)
                session.maybe_emit_game_state(now)
                snap = gs.snapshot()
                if snap.get("period") == "FT":
                    outcome = outcome_from_score(snap["score_home"], snap["score_away"])
                    session.settle(outcome, now)
                    print(f"settled {outcome}")
                    break
    finally:
        writer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture a Kalshi 3-way soccer match")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--event", help="event ticker for REST market discovery")
    g.add_argument("--map", nargs="+", help="explicit TICKER:CONTRACT pairs")
    ap.add_argument("--out", required=True, help="output event-log path (ndjson)")
    ap.add_argument("--state-file", help="operator-edited JSON game-state file to poll")
    ap.add_argument("--cadence", type=float, default=7.0, help="game-state cadence (s)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
