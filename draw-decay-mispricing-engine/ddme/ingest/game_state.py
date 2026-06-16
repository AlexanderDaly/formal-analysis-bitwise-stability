"""Score/clock/event providers (DESIGN.md S6).

The clock is the spine of the model, but Kalshi does not provide it -- it comes
from a sports data feed (or, as a v1 fallback, an operator typing the score).
Providers expose a uniform `snapshot()` returning the `game_state` payload fields
the event log expects. A real feed adapter implements the same interface.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol


class GameStateProvider(Protocol):
    def snapshot(self) -> dict: ...


@dataclass
class ManualGameState:
    """Operator-maintained game state (v1 fallback when no live feed).

    The operator updates fields as the match progresses; `snapshot()` reads them.
    `minute` can either be set explicitly or advanced from a kickoff wall-clock.
    """

    score_home: int = 0
    score_away: int = 0
    red_home: int = 0
    red_away: int = 0
    period: str = "1H"
    is_halftime: bool = False
    is_active_play: bool = True
    minute: float = 0.0
    kickoff_ts: float | None = None  # if set, minute auto-advances from wall clock

    def goal(self, home: bool) -> None:
        if home:
            self.score_home += 1
        else:
            self.score_away += 1

    def red_card(self, home: bool) -> None:
        if home:
            self.red_home += 1
        else:
            self.red_away += 1

    def set_period(self, period: str) -> None:
        self.period = period
        self.is_halftime = period == "HT"
        self.is_active_play = period in ("1H", "2H")

    def _minute_now(self) -> float:
        if self.kickoff_ts is not None and self.is_active_play:
            return max(self.minute, (time.time() - self.kickoff_ts) / 60.0)
        return self.minute

    def snapshot(self) -> dict:
        return {
            "minute": round(self._minute_now(), 3),
            "period": self.period,
            "score_home": self.score_home,
            "score_away": self.score_away,
            "red_home": self.red_home,
            "red_away": self.red_away,
            "is_halftime": self.is_halftime,
            "is_active_play": self.is_active_play,
        }


@dataclass
class CallbackGameState:
    """Wrap an external feed: `fn()` returns the game_state payload dict."""

    fn: Callable[[], dict]

    def snapshot(self) -> dict:
        return self.fn()
