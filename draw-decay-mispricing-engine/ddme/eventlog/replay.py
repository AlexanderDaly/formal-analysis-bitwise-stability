"""Point-in-time event-log replay (DESIGN.md S8).

Replays records in local_ts (== seq) order. The contract that prevents lookahead
bias: the replayer ONLY ever yields records in non-decreasing local_ts order, and
a consumer that builds state incrementally from yielded records therefore can
never see the future. `test_no_lookahead.py` asserts this invariant.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class Event:
    seq: int
    local_ts: float
    exch_ts: float | None
    type: str
    payload: dict[str, Any]


def replay(path: str | Path) -> Iterator[Event]:
    """Yield events in recorded (local_ts) order.

    Asserts monotonic non-decreasing local_ts so a corrupted/reordered log fails
    loudly rather than silently leaking future information.
    """
    last_ts = float("-inf")
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ts = rec["local_ts"]
            if ts < last_ts:
                raise ValueError(
                    f"event log out of order at seq={rec['seq']}: {ts} < {last_ts}"
                )
            last_ts = ts
            yield Event(
                seq=rec["seq"],
                local_ts=ts,
                exch_ts=rec.get("exch_ts"),
                type=rec["type"],
                payload=rec["payload"],
            )
