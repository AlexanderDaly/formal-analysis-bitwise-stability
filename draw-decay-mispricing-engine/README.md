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

## Code status (Day 3–5: pipeline end-to-end)

The full research loop now runs on synthetic data:

- `ddme/eventlog/` — append-only ndjson writer + point-in-time replay (rejects out-of-order logs).
- `ddme/storage/` — `schema.sql` (S7) + `snapshotter.py` (shared by live and backtest).
- `ddme/signal/` — `config.py`, `engine.py` (S9), `sizing.py` (S10 min-of-caps), `exits.py` (S11).
- `ddme/backtest/` — `cost_model.py`, `fill_model.py` (no mid-fills, latency, partials),
  `engine.py` (no-lookahead, dual PnL), `cv.py` (match-level walk-forward).
- `ddme/eval/` — `metrics.py` (Brier/log-loss/MDD/edge-captured/CVaR),
  `calibration.py` (reliability + ECE gate), `residuals.py` (S13 grouping + block-bootstrap CI).
- `ddme/synthetic.py` — fixture match/market generator with an **injected** market lag.
- `scripts/run_backtest.py` — generates data, backtests, prints model quality + residual surface + PnL.

```bash
pip install -e ".[dev]"
pytest -q                          # 26 passing
python scripts/run_backtest.py     # full pipeline on a synthetic dataset
```

**Demonstration result (synthetic fixture, proves plumbing only):** the residual
surface recovers the injected signature — `TIED` cell residual `+0.020`,
bootstrap CI `[+0.008,+0.031]`, positive forward-move correlation — yet the
executable PnL is **negative** while mid-to-mid is positive (edge captured ≈ −0.5).
That is falsification criterion **F2** firing on purpose: a real, forward-predictive
residual destroyed by spread + slippage + fees. The harness is built to surface
exactly this, not to hide it.

## Code status (Kalshi ingestion adapter)

Live market-data capture is implemented, with network transport separated from
processing so the core is unit-tested without a socket:

- `ddme/ingest/kalshi_auth.py` — RSA-PSS request signing (KalshiSigner).
- `ddme/ingest/orderbook.py` — L2 book maintainer + YES/NO → contract price conversion
  (best YES ask = 100 − best NO bid), depth, normalization to `MarketQuote`.
- `ddme/ingest/game_state.py` — score/clock providers (`ManualGameState` fallback + feed callback).
- `ddme/ingest/capture.py` — `CaptureSession`: parsed messages + game state → event log
  (byte-compatible with the backtest engine, so a captured match replays unchanged).
- `ddme/ingest/kalshi_ws.py`, `kalshi_rest.py` — async WS/REST transport (lazy `websockets`/`httpx`).
- `scripts/capture_match.py` — production capture CLI (creds via `KALSHI_KEY_ID` / `KALSHI_PEM_PATH`).

```bash
pip install -e ".[dev,live]"   # 'live' adds websockets/httpx/cryptography/tenacity
pytest -q                       # 34 passing
# live capture (needs creds + network):
KALSHI_KEY_ID=... KALSHI_PEM_PATH=... python scripts/capture_match.py \
    --map TICKER_HOME:HOME TICKER_TIE:DRAW TICKER_AWAY:AWAY \
    --out data/raw/civ_ecu.ndjson --state-file data/raw/civ_ecu.state.json
```

The ingest package imports cleanly even without `websockets`/`httpx` (lazy imports);
only live capture needs them. Captured logs feed the existing backtest/eval loop verbatim.

## Code status (DuckDB materialization, operator dashboard, live-path verification)

The system is now feature-complete for research/paper use:

- `ddme/storage/duckdb_store.py` — materialize snapshots/settlements/fills into DuckDB
  and query the residual surface in SQL (lazy `duckdb`, `.[analysis]`).
- `ddme/dashboard/render.py` — dependency-free text operator console (probability
  surface, residual, market, risk flags, signal, calibration warning).
- `ddme/dashboard/app.py` — optional Streamlit UI over the same objects (`.[dashboard]`).
- `scripts/replay_dashboard.py` — replays a log through the **real engine's** `on_decision`
  hook (no parallel code path) and prints operator frames.
- Live-path verification: `tests/test_live_path_replay.py` drives recorded-shape Kalshi
  messages (`data/samples/kalshi_ws_sample.json`) through the WS parser (fake transport)
  and through CaptureSession → event log → backtest, confirming a real capture replays
  through the unchanged research loop.

```bash
pip install -e ".[dev,live,analysis,dashboard]"
pytest -q                              # 42 passing
python scripts/replay_dashboard.py     # operator console on a synthetic match
streamlit run ddme/dashboard/app.py -- data/raw/match.ndjson   # optional UI
```

**Verified here:** model core, no-lookahead backtest, signal/sizing/exit logic,
residual surface + calibration, Kalshi order-book normalization, capture→backtest
parity, DuckDB materialization, and the operator console — all on synthetic/recorded
fixtures. **Not verified:** the live WS/REST socket against the real Kalshi API
(no creds/network here) — smoke-test against Kalshi's demo before trusting it. A real
sports clock/score feed plugs into the `GameStateProvider` interface (manual = v1 fallback).

## Code status (model fitting + isotonic recalibration)

Closes falsification criterion **F4** — a residual is only *market* mispricing if
the model is calibrated, so the model is now **fitted** rather than guessed:

- `ddme/model/fit.py` — Dixon-Coles MLE: `fit_league_rates()` (→ `ModelParams`
  anchors) and the canonical per-team `fit_dixon_coles()` (attack/defence ratings
  + home advantage + `rho`), with optional exponential time-decay weighting.
- `ddme/eval/recalibration.py` — isotonic recalibration via pool-adjacent-violators
  (no sklearn dependency): `IsotonicCalibrator`, `PerCellCalibrator` (per
  conditioning cell with a global fallback for sparse cells), and `ThreeWayCalibrator`
  (HOME/DRAW/AWAY, renormalised). All serialize to/from dict.
- `scripts/fit_model.py` — fits league rates from scorelines, then shows per-cell
  isotonic recalibration lowering ECE/Brier/log-loss **out-of-sample** on backtest
  snapshots (train on early matches, test on later).

```bash
pytest -q                       # 53 passing
python scripts/fit_model.py     # DC fit + out-of-sample recalibration demo
```

The recalibration gates the residual: only after `p̂` is calibrated in a cell can a
residual there be attributed to the market. Wiring a fitted+calibrated model into
the live snapshotter is the natural next step.
