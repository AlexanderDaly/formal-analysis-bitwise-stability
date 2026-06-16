"""Residual analysis (DESIGN.md S13).

residual = model_p(DRAW) - market_mid(DRAW).

Two questions, kept separate:
  1. Is the residual real edge or model error?  -> requires calibration (S12).
  2. Does residual sign predict forward repricing? -> forward-move correlation.

Grouping cells: minute bucket, score state, first/second half, halftime.
All group stats report n and a block-bootstrap CI (resample by match), because
tiny-n cells with huge residuals are the classic overfit mirage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ddme.models import Snapshot

MINUTE_BUCKETS = [(0, 15), (15, 30), (30, 40), (40, 46), (46, 60), (60, 75), (75, 200)]


@dataclass
class Row:
    event_id: str
    residual: float
    draw_outcome: int          # 1 if match settled DRAW
    forward_move: float        # mid(t+h) - mid(t), within match (nan if none)
    minute: float
    score_state: str
    period_half: str           # '1H'|'2H'
    is_halftime: bool
    clean: bool                # not event-adjacent and data_quality OK


def minute_bucket(minute: float) -> str:
    for lo, hi in MINUTE_BUCKETS:
        if lo <= minute < hi:
            return f"{lo}-{hi}"
    return "other"


def build_rows(
    snapshots: list[Snapshot],
    outcomes: dict[str, str],
    horizon_s: float = 60.0,
) -> list[Row]:
    """Attach draw outcome and within-match forward mid move to each snapshot."""
    by_event: dict[str, list[Snapshot]] = {}
    for s in snapshots:
        by_event.setdefault(s.event_id, []).append(s)

    rows: list[Row] = []
    for event_id, snaps in by_event.items():
        snaps = sorted(snaps, key=lambda s: s.snapshot_ts)
        if event_id not in outcomes:
            # a missing outcome silently mislabelled as non-draw would poison the
            # whole residual surface; fail loudly instead.
            raise KeyError(f"no settled outcome for event_id {event_id!r}")
        draw_outcome = int(outcomes[event_id] == "DRAW")
        for idx, s in enumerate(snaps):
            fwd = float("nan")
            target_ts = s.snapshot_ts + horizon_s
            for future in snaps[idx + 1:]:
                if future.snapshot_ts >= target_ts:
                    fwd = future.mid - s.mid
                    break
            rows.append(Row(
                event_id=event_id,
                residual=s.residual if s.residual is not None else float("nan"),
                draw_outcome=draw_outcome,
                forward_move=fwd,
                minute=s.match_minute,
                score_state=s.score_state,
                period_half="1H" if s.match_minute < 45 else "2H",
                is_halftime=s.is_halftime,
                clean=(not s.event_adjacent) and s.data_quality == "OK",
            ))
    return rows


@dataclass
class GroupStat:
    cell: str
    n: int
    mean_residual: float
    ci_lo: float
    ci_hi: float
    forward_corr: float        # corr(residual, forward_move)


def _block_bootstrap_ci(
    rows: list[Row], n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """CI for mean residual, resampling whole matches (blocks)."""
    rng = np.random.default_rng(seed)
    by_event: dict[str, list[float]] = {}
    for r in rows:
        if np.isnan(r.residual):  # NaNs would collapse the bootstrap mean
            continue
        by_event.setdefault(r.event_id, []).append(r.residual)
    event_ids = list(by_event.keys())
    if len(event_ids) < 2:
        vals = [v for vs in by_event.values() for v in vs]  # finite residuals only
        m = float(np.mean(vals)) if vals else float("nan")
        return m, m
    means = []
    for _ in range(n_boot):
        sampled = rng.choice(event_ids, size=len(event_ids), replace=True)
        vals = [v for eid in sampled for v in by_event[eid]]
        means.append(np.mean(vals))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _forward_corr(rows: list[Row]) -> float:
    pairs = [
        (r.residual, r.forward_move)
        for r in rows
        if not np.isnan(r.forward_move) and not np.isnan(r.residual)
    ]
    if len(pairs) < 3:
        return float("nan")
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def group_by(
    rows: list[Row], key: str, clean_only: bool = True
) -> list[GroupStat]:
    """Group residual stats by one of: 'minute', 'score_state', 'half', 'halftime'."""
    rs = [r for r in rows if r.clean] if clean_only else list(rows)

    def cell_of(r: Row) -> str:
        if key == "minute":
            return minute_bucket(r.minute)
        if key == "score_state":
            return r.score_state
        if key == "half":
            return r.period_half
        if key == "halftime":
            return "HT" if r.is_halftime else "active"
        raise ValueError(f"unknown grouping key {key}")

    cells: dict[str, list[Row]] = {}
    for r in rs:
        cells.setdefault(cell_of(r), []).append(r)

    out: list[GroupStat] = []
    for cell, group in sorted(cells.items()):
        resids = [g.residual for g in group if not np.isnan(g.residual)]
        if not resids:
            continue
        lo, hi = _block_bootstrap_ci(group)
        out.append(GroupStat(
            cell=cell, n=len(resids),
            mean_residual=float(np.mean(resids)),
            ci_lo=lo, ci_hi=hi,
            forward_corr=_forward_corr(group),
        ))
    return out
