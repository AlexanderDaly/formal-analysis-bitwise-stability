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

**Status:** specification. No code yet — see §14/§18 for the build order.
