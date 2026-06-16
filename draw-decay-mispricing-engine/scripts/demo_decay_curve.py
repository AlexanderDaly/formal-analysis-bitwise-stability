"""Print the draw-decay curve for a tied match (DESIGN.md Day 2 sanity plot).

Run: python scripts/demo_decay_curve.py

Shows, minute by minute, how the model's DRAW probability climbs in a 0-0 match
as the clock decays -- the mechanical effect the hypothesis claims the live
market repriced with a lag. This is a sanity check, NOT evidence of edge.
"""

from __future__ import annotations

from ddme.model.fair_value import fair_value
from ddme.models import MatchState, ModelParams


def main() -> None:
    params = ModelParams()  # baseline
    print(f"model={params.version}  lambdas/90=({params.lambda_home0},{params.lambda_away0})"
          f"  rho={params.rho}  T={params.t_total}")
    print(f"{'min':>4} {'P(HOME)':>8} {'P(DRAW)':>8} {'P(AWAY)':>8}  (score 0-0)")
    for minute in range(0, 95, 5):
        p = fair_value(MatchState(event_id="demo", minute=float(minute)), params)
        print(f"{minute:>4} {p.home:>8.3f} {p.draw:>8.3f} {p.away:>8.3f}")

    print("\nNote: rising P(DRAW) is mechanical and known to the market.")
    print("The research question is whether the live market LAGS this -- see DESIGN.md.")


if __name__ == "__main__":
    main()
