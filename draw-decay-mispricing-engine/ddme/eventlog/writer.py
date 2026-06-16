"""Append-only event-log writer (DESIGN.md S6).

The event log is the single source of truth. Every record is immutable,
monotonically sequenced, and stamped with local receive time (and optional
exchange time). Live and backtest consume the SAME log, guaranteeing parity and
bit-identical replay.

Format: newline-delimited JSON (ndjson). One JSON object per line:
  {"seq": int, "local_ts": float, "exch_ts": float|null, "type": str, "payload": {...}}

Event types (v1):
  "book"        -> {contract, bid, ask, bid_size, ask_size}
  "game_state"  -> {minute, period, score_home, score_away, red_home, red_away,
                    shots_home, shots_away, sot_home, sot_away, xg_home, xg_away,
                    is_halftime, is_active_play, discrete_event}
  "settlement"  -> {outcome}  # "HOME"|"DRAW"|"AWAY"; appears once, last
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class EventLogWriter:
    """Sequenced append-only writer. `seq` is assigned in arrival order."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._fh = self.path.open("w", encoding="utf-8")

    def append(
        self,
        local_ts: float,
        type_: str,
        payload: dict[str, Any],
        exch_ts: float | None = None,
    ) -> int:
        rec = {
            "seq": self._seq,
            "local_ts": local_ts,
            "exch_ts": exch_ts,
            "type": type_,
            "payload": payload,
        }
        self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self._seq += 1
        return rec["seq"]

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()

    def __enter__(self) -> "EventLogWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
