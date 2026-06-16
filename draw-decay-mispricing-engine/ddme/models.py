"""Typed data models (DESIGN.md S7).

Pydantic models for the point-in-time state the model consumes and the params
that configure it. Kept dependency-light so the math layer can be imported
without the storage/live stack.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class Period(str, Enum):
    PRE = "PRE"
    FIRST_HALF = "1H"
    HALFTIME = "HT"
    SECOND_HALF = "2H"
    FULLTIME = "FT"


Contract = Literal["HOME", "DRAW", "AWAY"]
ModelMode = Literal["baseline", "strong"]


class MatchState(BaseModel):
    """Point-in-time match state available to the model at decision time.

    Every field here must be knowable from records with local_ts <= decision time
    (DESIGN.md S8). Live-event fields are optional so the baseline can run on
    clock+score alone.
    """

    event_id: str
    minute: float = Field(ge=0, description="elapsed regular-time minutes")
    period: Period = Period.FIRST_HALF
    is_halftime: bool = False
    is_active_play: bool = True

    score_home: int = Field(ge=0, default=0)
    score_away: int = Field(ge=0, default=0)

    # live-event aggregates (None => baseline ignores them); counts/xG are non-negative
    red_home: int = Field(ge=0, default=0)
    red_away: int = Field(ge=0, default=0)
    shots_home: Optional[int] = Field(ge=0, default=None)
    shots_away: Optional[int] = Field(ge=0, default=None)
    sot_home: Optional[int] = Field(ge=0, default=None)
    sot_away: Optional[int] = Field(ge=0, default=None)
    xg_home: Optional[float] = Field(ge=0, default=None)
    xg_away: Optional[float] = Field(ge=0, default=None)
    xg_home_w5: Optional[float] = Field(ge=0, default=None)
    xg_away_w5: Optional[float] = Field(ge=0, default=None)
    momentum_home: Optional[float] = None
    momentum_away: Optional[float] = None

    @property
    def is_tied(self) -> bool:
        return self.score_home == self.score_away

    @property
    def score_state(self) -> str:
        d = self.score_home - self.score_away
        if d == 0:
            return "TIED"
        side = "HOME" if d > 0 else "AWAY"
        mag = min(abs(d), 2)
        return f"{side}_LEAD_{mag}{'+' if abs(d) > 2 else ''}"


class ModelParams(BaseModel):
    """Configuration for fair_value (DESIGN.md S3-S5)."""

    mode: ModelMode = "baseline"
    version: str = "baseline-0.1.0"

    # total regulation length incl. expected stoppage (DESIGN.md S3.4)
    t_total: float = Field(gt=0, default=92.0)

    # pre-match per-90 expected goals per side (anchors total scoring rate)
    lambda_home0: float = Field(ge=0, default=1.35)
    lambda_away0: float = Field(ge=0, default=1.25)

    # Dixon-Coles dependence (0 => independent Poisson)
    rho: float = -0.05

    jmax: int = Field(ge=0, default=10)

    # --- strong-model multipliers (DESIGN.md S5a); ignored in baseline ---
    # red card: drop carded team's intensity, raise opponent's
    redcard_self_mult: float = 0.75
    redcard_opp_mult: float = 1.15
    # late-half phase uplift (smooth, applied to remaining intensity)
    phase_late_uplift: float = 1.10
    # game-state: leader eases off, trailer pushes
    leader_mult: float = 0.92
    trailer_mult: float = 1.08
    # weight on live xG-rate vs pre-match prior when blending (0..1)
    live_xg_weight: float = Field(ge=0, le=1, default=0.5)


class MarketQuote(BaseModel):
    """Top-of-book for one contract at a point in time (prices in [0,1]).

    Prices are constrained to [0,1] and sizes to >=0. A transiently *crossed*
    book (ask < bid) is NOT rejected here -- it is a real, if brief, market state
    that the snapshotter flags via data_quality='CROSSED_BOOK' rather than
    crashing the live loop.
    """

    contract: Contract
    bid: float = Field(ge=0, le=1)
    ask: float = Field(ge=0, le=1)
    bid_size: float = Field(ge=0, default=0.0)
    ask_size: float = Field(ge=0, default=0.0)

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def spread(self) -> float:
        return self.ask - self.bid

    @property
    def microprice(self) -> float:
        denom = self.bid_size + self.ask_size
        if denom <= 0:
            return self.mid
        # size-weighted toward the side with more depth
        return (self.ask * self.bid_size + self.bid * self.ask_size) / denom


class Snapshot(BaseModel):
    """One row of joint state for one (event, contract) at one instant (S7)."""

    event_id: str
    contract: Contract
    snapshot_ts: float
    exch_ts: Optional[float] = None

    # game state (subset of MatchState denormalized onto the row)
    match_minute: float
    period: Period
    is_halftime: bool
    is_active_play: bool
    score_home: int
    score_away: int
    score_state: str

    # market microstructure
    best_bid: float
    best_ask: float
    bid_size: float
    ask_size: float
    mid: float
    spread: float

    # model outputs (filled by the model layer, never by market data)
    model_p: Optional[float] = None
    residual: Optional[float] = None
    model_version: Optional[str] = None

    # bookkeeping
    event_adjacent: bool = False
    data_quality: str = "OK"
