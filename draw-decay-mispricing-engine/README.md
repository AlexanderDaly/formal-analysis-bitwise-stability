# Draw Decay Mispricing Engine (DDME)

Research-only, paper-trading-first system for testing a **market-microstructure hypothesis**
in Kalshi-style 3-way ("regular time": HOME / DRAW / AWAY) soccer prediction markets.

**Hypothesis (skeptical framing):** live markets may *lag* the mechanical rise in
draw probability as game-clock time decays in tied, low-event states (esp. before
halftime), creating a transient, possibly capturable residual — *if* it survives
spread, fees, slippage, and fill uncertainty. Default prior is that it does **not**.

This is a research instrument designed to **disprove its own premise cheaply**.
It does not assume profitability and does not auto-trade; it supports a human
operator with calibrated probability surfaces, an honest residual, and risk warnings.

➡️ **Full engineering spec: [`DESIGN.md`](./DESIGN.md)** — hand this to a coding agent.

Contents of the spec:
1. Problem statement · 2. Formal hypothesis (H0/H1 + falsification criteria) ·
3. Live fair-value math (Poisson convolution + Dixon–Coles) · 4. Baseline model ·
5. State-aware strong model · 6. Kalshi data architecture · 7. Snapshot schema ·
8. No-lookahead backtest methodology · 9. Signals (buy/sell/no-trade/kill switches) ·
10. Position sizing · 11. Exit logic · 12. Evaluation metrics · 13. Residual analysis ·
14. Prototype plan · 15. Libraries · 16. Pseudocode · 17. Repo layout ·
18. First-week roadmap · Appendices (assumptions, "kill it fast" checklist, glossary).

## Code status (Day 1–2 of the roadmap)

The math core is implemented and tested:

- `ddme/models.py` — typed `MatchState` / `ModelParams` (pydantic).
- `ddme/model/poisson.py` — truncated remaining-goals convolution.
- `ddme/model/dixon_coles.py` — low-score dependence correction.
- `ddme/model/intensity.py` — baseline (clock decay) + strong (state-aware) remaining-xG.
- `ddme/model/fair_value.py` — `fair_value(state, params) -> Probs` (HOME/DRAW/AWAY).
- `tests/` — property tests (sum-to-1, monotone draw decay, decay→1 at FT, red-card shift, DC>indep).
- `scripts/demo_decay_curve.py` — prints the tied-match decay curve.

```bash
pip install -e ".[dev]"
pytest -q                          # 11 passing
python scripts/demo_decay_curve.py # sanity: P(DRAW) climbs 0.28 -> 0.95 in a 0-0 match
```

**Not yet built** (see §6–§16 of DESIGN.md): ingestion, snapshot storage, backtest
engine, signal/sizing/exit engines, dashboard. The fair-value layer is intentionally
pure (no microstructure inputs) so the residual stays attributable to the market.
