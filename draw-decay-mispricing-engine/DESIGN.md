# Draw Decay Mispricing Engine (DDME)

**A research and prototyping specification for testing a live-market microstructure hypothesis in Kalshi-style 3-way soccer markets.**

Status: research-only, paper-trading first. This document is a build spec to hand to a coding agent (Codex/Claude/etc.). It is deliberately skeptical: nothing here assumes the edge exists. The system's primary job is to *falsify* the hypothesis cheaply, and only secondarily to support a human operator if a residual edge survives costs.

---

## 0. Reading guide

- Sections 1–5: the science (problem, hypothesis, math, models).
- Sections 6–8: the plumbing (data architecture, schema, leakage-safe backtest).
- Sections 9–13: the decision layer (signals, sizing, exits, evaluation, residuals).
- Sections 14–18: the build (prototype plan, libs, pseudocode, repo layout, roadmap).
- Appendix A: assumptions and known failure modes.
- Appendix B: a "kill the hypothesis fast" checklist.

A glossary of terms (fair value, residual, edge, slippage, etc.) is in Appendix C.

---

## 1. Problem statement

We trade Kalshi-style binary contracts on the **regular-time** (90-minute + stoppage, pre-extra-time) outcome of a soccer match, structured as three mutually exclusive, collectively exhaustive contracts:

- `HOME` — Team A wins in regular time
- `DRAW` — match is tied at end of regular time
- `AWAY` — Team B wins in regular time

Each contract settles at $1 if true, $0 otherwise. Their fair probabilities sum to 1; their fair prices sum to ~$1 minus the market's effective spread/vig.

**The narrow, testable claim** is *not* "we can predict soccer." It is a microstructure claim:

> In **tied, low-event** match states, the conditional probability of `DRAW` rises mechanically as game-clock time decays (fewer remaining minutes ⇒ fewer expected remaining goals ⇒ higher chance the current 0–0 / X–X scoreline holds). We hypothesize the **live market repriced the DRAW contract with a lag** relative to this mechanical decay, creating transient mispricing — most visible **approaching halftime** and during **quiet states** — that may be capturable before the halftime repricing spike.

The deliverable is a system that:
1. Computes a **model fair value** for HOME/DRAW/AWAY every 5–10 s of live time.
2. Compares it to the **market mid** (and to executable bid/ask).
3. Measures the **residual** = `p_model(DRAW) − mid(DRAW)`.
4. Determines whether a **repeatable, signed residual** exists, conditional on state, that **survives spread, fees, slippage, and fill uncertainty**.
5. Surfaces this to a human operator with calibrated probability surfaces, risk flags, and timing — not blind auto-execution.

**Scope boundaries.**
- One market family: 3-way regular-time soccer.
- One contract of primary interest: `DRAW` (HOME/AWAY are modeled for consistency and hedging, not as the primary signal).
- Paper trading only until the residual is shown to be real and cost-survivable out-of-sample.

**Out of scope (v1):** moneyline/2-way markets, Asian handicaps, totals, in-play extra-time/penalty markets, cross-venue arbitrage, latency arbitrage against the feed.

---

## 2. Formal hypothesis

Let `t` be elapsed regular-time minutes, `T` total regulation length (treat as 90 + expected stoppage; see §3.4). Let `s = (g_home, g_away)` be the current score, `Φ` the pre-match strength/context vector, and `M` the market microstructure state (mid, spread, depth).

Define:
- `p*(DRAW | t, s, Φ)` — the (unknown) true conditional probability of regular-time draw.
- `p̂(DRAW | t, s, Φ)` — our model estimate.
- `m(DRAW | t)` — market mid for DRAW at time `t`.
- Residual `r(t) = p̂(DRAW | t, s, Φ) − m(DRAW | t)`.

**H0 (null):** After conditioning on observable state, `E[r(t) · forward_market_move] ≤ 0` net of costs. There is no exploitable, signed lag; market mid is an efficient estimator of the decayed draw probability up to noise and vig. Any apparent edge is consumed by spread + fees + slippage + adverse selection.

**H1 (alternative):** In the conditioning cell *{tied score, low event rate, t approaching halftime or quiet state}*, there exists a **positive expected forward repricing** of DRAW that the lagging market has not yet incorporated, such that `E[net PnL | enter when r(t) > τ] > 0` after all costs, and this persists out-of-sample.

**Falsification criteria (we reject H1 if any hold on held-out data):**
- F1: Sign of `r(t)` does not predict forward mid move (rank correlation ≈ 0 or negative) in the target cells.
- F2: Positive gross edge fully erodes once realistic fill, spread, and fees are applied (net Sharpe ≤ 0, net expectancy ≤ 0).
- F3: Apparent edge is concentrated in a handful of matches / illiquid prints and disappears under match-level cross-validation.
- F4: Model `p̂` is itself miscalibrated in the target cells (so the "residual" is just model error, not market error).

F4 is the trap that kills most of these ideas: **a residual is only market mispricing if the model is well-calibrated in the same cell.** Calibration (§12, §13) is therefore a *gate*, not a nice-to-have.

---

## 3. Mathematical model for live fair value

### 3.1 Core object: remaining-goals distribution

Regular-time outcome is determined by goals scored by each team over the remaining time `[t, T]`, added to the current score. Model remaining goals as counting processes with time-varying intensities:

- `N_home(t→T)` ~ remaining home goals
- `N_away(t→T)` ~ remaining away goals

Let `Λ_h(t) = ∫_t^T λ_h(u) du` and `Λ_a(t) = ∫_t^T λ_a(u) du` be the **remaining expected goals** for each side from now to end of regulation, where `λ_h, λ_a` are instantaneous scoring intensities (per minute), conditional on state.

Under a **conditional independent-Poisson** approximation (baseline; relaxed later):

```
P(home scores j more) = Pois(j; Λ_h)
P(away scores k more) = Pois(k; Λ_a)
```

Final score = `(g_home + j, g_away + k)`. Then:

```
p(DRAW) = Σ_{j,k : g_home+j == g_away+k}  Pois(j;Λ_h)·Pois(k;Λ_a)
p(HOME) = Σ_{j,k : g_home+j  > g_away+k}  Pois(j;Λ_h)·Pois(k;Λ_a)
p(AWAY) = 1 − p(DRAW) − p(HOME)
```

Truncate `j,k` at a safe max (e.g. 10 each — `P` beyond is negligible for soccer).

**Special case, current 0–0:** draw final = both score equal counts. `p(DRAW|0-0) = Σ_n Pois(n;Λ_h)·Pois(n;Λ_a)`. As `t→T`, `Λ_h,Λ_a→0`, so `Pois(0)→1` and `p(DRAW)→1`. This monotone climb in tied states is the **mechanical decay** the hypothesis is about. Note it is *not free money* — the market knows this too; the claim is purely about the **lag/speed** of repricing.

### 3.2 Dependence correction (Dixon–Coles style)

Independent Poisson misprices low-score lines (0-0, 1-0, 0-1, 1-1 are correlated). Apply a **Dixon–Coles** low-score adjustment `τ_{DC}(j,k; ρ)` to the joint pmf for the affected cells, with dependence parameter `ρ` fit on historical full-time scorelines:

```
P(j,k) = τ_DC(g_home+j, g_away+k; ρ) · Pois(j;Λ_h) · Pois(k;Λ_a)
```

then renormalize. This matters because the DRAW probability is dominated by exactly those low-score cells.

### 3.3 Bivariate alternative

If data supports it, replace independent Poisson with a **bivariate Poisson** (Karlis–Ntzoufris) with covariance term `λ_3`, which naturally inflates draw mass. Treat this as a v2 model behind the same interface. Keep the independent+DC model as the interpretable baseline.

### 3.4 Time normalization & stoppage

`T` is not exactly 90. Model `T = 90 + E[stoppage]`, where expected stoppage depends on half and events (goals, cards, subs, VAR). v1: use a fixed prior (e.g. +2 first half, +4 second half). v2: regress added time on event counts. **Clock handling is a known leakage and edge-distortion risk** — the last minutes are where draw probability moves fastest and where stoppage uncertainty is largest, so be conservative.

### 3.5 Intensity model

`λ_h(u), λ_a(u)` are the heart of the system. Decompose multiplicatively:

```
λ_h(u) = λ_base · σ_attack_home · σ_defense_away · κ_gamestate(u) · κ_redcard(u) · κ_phase(u)
λ_a(u) = λ_base · σ_attack_away · σ_defense_home · κ_gamestate(u) · κ_redcard(u) · κ_phase(u)
```

- `λ_base`: league-average per-team goals/minute (~2.6 total goals/90 ⇒ ~0.0145/min/team as a starting prior).
- `σ_*`: pre-match attack/defense ratings (from market-implied goal totals and/or ratings).
- `κ_gamestate`: teams chasing/protecting a lead change intensity (a leading team often slows down — relevant to whether draws persist).
- `κ_redcard`: a sent-off player materially drops that team's `λ` and raises the opponent's.
- `κ_phase`: empirically goals are slightly more frequent late in halves and in 2nd half; encode as a smooth multiplier.

The baseline (§4) sets all `κ=1` and `σ` from market totals only. The strong model (§5) makes `λ` live-state-dependent.

### 3.6 From fair probability to fair price

Fair *price* ≠ fair probability once you account for the market's vig and your own costs:

```
fair_value_prob(DRAW)      = p̂(DRAW)                       # what we believe
fair_mid_target(DRAW)      = p̂(DRAW)                       # compare to market mid
executable_buy_threshold   = p̂(DRAW) − required_edge − half_spread − fees − slippage_buffer
executable_sell_threshold  = p̂(DRAW) + required_edge + half_spread + fees + slippage_buffer
```

`required_edge` is a configurable minimum (e.g. 2–4¢ on a $1 contract) to cover model uncertainty and adverse selection. **All thresholds are in price units net of cost** — gross signals are never traded.

---

## 4. Baseline model (remaining-time Poisson)

Minimal, fully specified, deterministic — the control against which everything else is judged.

**Inputs:** current minute `t`, total `T=92`, current score `s`, pre-match `λ_h0, λ_a0` (per-90 expected goals derived from market totals/odds or a flat prior).

**Steps:**
1. Remaining-time fraction `f = max(0, (T − t)/T)`.
2. Remaining expected goals: `Λ_h = λ_h0 · f`, `Λ_a = λ_a0 · f`. (Flat intensity over time — deliberately naive.)
3. Compute `p(HOME/DRAW/AWAY)` via the truncated independent-Poisson convolution (§3.1), optionally with DC correction.
4. Output the three probabilities and a timestamp.

**Properties / why it's the baseline:**
- Zero live-event inputs (no shots/xG/cards) — isolates the pure clock-decay effect.
- Monotone, interpretable, fast (closed-form-ish).
- If the *baseline* already shows a positive residual vs market in tied states, that is the cleanest possible evidence for the hypothesis (and the least overfit). The strong model exists mainly to (a) improve calibration and (b) avoid trading into states where live events already justify the market price.

---

## 5. Strong model (state-aware live intensity)

Same convolution machinery, but `λ_h(u), λ_a(u)` become functions of live state. Two acceptable implementations; build the first, keep the second as an upgrade behind the same interface:

**5a. Structured multiplicative model (interpretable, ships first).**
`λ` per §3.5 with calibrated multipliers:

| Feature | Enters as | Effect on `λ` |
|---|---|---|
| current minute / phase | `κ_phase(u)` | smooth late-half uplift |
| current score / game state | `κ_gamestate` | leader slows, trailer pushes |
| pre-match strength | `σ_attack`, `σ_defense` | sets team baselines |
| implied goal totals (market) | calibrates `λ_h0+λ_a0` | anchors total scoring rate |
| red cards | `κ_redcard` | −X% to carded team, +Y% to opponent |
| shots | short-window rate feature | mild `λ` uplift while elevated |
| shots on target | stronger uplift | weights more than raw shots |
| live xG (if available) | best in-play scoring proxy | drives `λ` directly when present |
| pressure/momentum proxy | EWMA of shots/SoT/xG/possession-in-final-third | transient `λ` modulation |
| halftime vs active play | state flag | **no live goal flow during HT**; clock effectively paused; market often repriced |
| bid/ask spread | not in `λ` — in cost layer | gates tradability |
| liquidity / depth | not in `λ` — in sizing layer | caps size, scales slippage |
| fees & slippage | not in `λ` — in cost layer | net thresholds (§3.6) |

Momentum/shot/xG features are **mean-reverting transients**: encode them as multipliers that decay back to 1 over a few minutes (EWMA half-life ~3–5 min). The danger is overfitting noise; keep the number of live multipliers small and regularized.

**5b. Learned conditional model (upgrade).**
Train a calibrated classifier (gradient-boosted trees or a small neural net) to predict regular-time outcome directly from the live feature vector, then **isotonic/Platt-calibrate** its outputs per state cell. Use it *only if* it beats 5a on out-of-sample log loss **and** stays calibrated. A learned model that is more accurate but less calibrated is worse for this task (see F4).

**Critical design rule:** the microstructure features (spread, liquidity, fees, slippage) **never enter the probability model**. They enter the **decision/cost/sizing layers**. Mixing them contaminates the residual measurement — the whole experiment depends on `p̂` being a pure outcome estimate so the residual is attributable to the market, not to us.

---

## 6. Kalshi market-data architecture

```
                        ┌────────────────────────────────────────────┐
                        │                INGESTION                    │
  Kalshi WS/REST  ──►   │  orderbook_ingestor   trade_ingestor        │
  Sports feed     ──►   │  game_state_ingestor (score/clock/events)   │
                        └───────────────┬────────────────────────────┘
                                        │ normalized events
                                        ▼
                        ┌────────────────────────────────────────────┐
                        │            EVENT LOG (append-only)          │
                        │   ndjson / Parquet, monotonic seq + ts      │
                        │   single source of truth, replayable        │
                        └───────────────┬────────────────────────────┘
                                        │
                ┌───────────────────────┼───────────────────────┐
                ▼                       ▼                       ▼
        ┌──────────────┐      ┌──────────────────┐    ┌──────────────────┐
        │  SNAPSHOTTER │      │   STORAGE (DB)   │    │   REPLAY ENGINE  │
        │ 5–10s state  │ ───► │ snapshots, books │    │ feeds backtester │
        │ assembler    │      │ trades, events   │    │ in event order   │
        └──────────────┘      └──────────────────┘    └────────┬─────────┘
                                                               ▼
                                            ┌────────────────────────────────┐
                                            │   MODEL → SIGNAL → (PAPER) EXEC │
                                            │   + EVALUATION + DASHBOARD      │
                                            └────────────────────────────────┘
```

**Components.**

1. **Order book ingestion.** Subscribe to Kalshi order-book deltas for the three contracts of a tracked event. Maintain an in-memory L2 book per contract; on every delta, append a normalized `book_delta` event AND periodically emit a `book_snapshot`. Record top-of-book (best bid/ask + sizes) and a few levels of depth. Stamp **both** exchange time and local receive time (clock skew matters for leakage analysis).

2. **Trade ingestion.** Subscribe to executions; append `trade` events (price, size, aggressor side if available, ts). Trades give realized liquidity and are the basis for fill modeling.

3. **Score/time/event ingestion.** From a sports data feed (or manual operator entry as a fallback in v1): `score_change`, `clock_update`, `period_change` (KO, HT, 2H start, FT), `red_card`, `shot`, `shot_on_target`, `xg_update`. Clock is the spine of the model; treat feed latency explicitly.

4. **Storage schema.** Append-only event log as the source of truth; derived tables (snapshots, books, trades, events, settlements) materialized from it. See §7.

5. **Replayable event log.** Every input is an immutable, sequenced, timestamped record. The backtester consumes the *same* log the live system saw, in arrival order, guaranteeing live/backtest parity and reproducibility (a fixed log replays bit-identically).

6. **Backtesting engine.** Deterministic replay of the event log through the *exact same* model/signal code paths as live (shared library), with a simulated matching/fill model and cost model. See §8.

**Design principles.** Single source of truth = the event log. Live and backtest share one code path. Everything is timestamped twice (exchange + local). Idempotent, resumable ingestion (dedupe on `(source, seq)`). Local-first: SQLite/DuckDB + Parquet, no cloud dependency for research.

---

## 7. Snapshot schema (5–10 s cadence)

The snapshot is the unit of analysis: one row = full joint state of one match-market at one instant. Cadence: every 5–10 s of wall-clock during live play; also force a snapshot immediately **after** any discrete event (goal, card, period change) — flagged so we can exclude event-adjacent rows from clean residual analysis.

```sql
-- One row per (event_id, contract, snapshot_ts). DRAW is the focus; HOME/AWAY mirror.
CREATE TABLE snapshots (
  snapshot_id        TEXT PRIMARY KEY,      -- uuid
  event_id           TEXT NOT NULL,         -- match identifier
  contract           TEXT NOT NULL,         -- 'HOME' | 'DRAW' | 'AWAY'
  snapshot_ts        REAL NOT NULL,         -- local receive time (epoch s)
  exch_ts            REAL,                  -- exchange-reported time
  -- game state
  match_minute       REAL,                  -- normalized elapsed regular-time min
  period             TEXT,                  -- 'PRE'|'1H'|'HT'|'2H'|'FT'
  is_halftime        INTEGER,               -- 0/1
  is_active_play     INTEGER,               -- 0/1 (false during HT/stoppages)
  score_home         INTEGER,
  score_away         INTEGER,
  score_state        TEXT,                  -- 'TIED'|'HOME_LEAD_1'|'AWAY_LEAD_1'|...
  -- live event aggregates (cumulative + recent-window)
  red_home           INTEGER, red_away      INTEGER,
  shots_home         INTEGER, shots_away    INTEGER,
  sot_home           INTEGER,  sot_away     INTEGER,
  xg_home            REAL,     xg_away      REAL,        -- nullable
  xg_home_w5         REAL,     xg_away_w5   REAL,        -- last-5-min window
  momentum_home      REAL,     momentum_away REAL,       -- EWMA proxy, nullable
  -- pre-match context (denormalized for convenience)
  prematch_lambda_home REAL, prematch_lambda_away REAL,
  prematch_fav         TEXT,  prematch_fav_strength REAL,
  implied_total_goals  REAL,
  -- market microstructure (this contract)
  best_bid           REAL, best_ask        REAL,
  bid_size           REAL, ask_size        REAL,
  mid                REAL,                  -- (bid+ask)/2
  spread             REAL,                  -- ask-bid
  microprice         REAL,                  -- size-weighted
  depth_bid_3        REAL, depth_ask_3     REAL,         -- cum size top 3 levels
  last_trade_px      REAL, last_trade_sz   REAL, last_trade_ts REAL,
  -- model outputs (filled by model layer, never by market data)
  model_p            REAL,                  -- p̂ for this contract
  residual           REAL,                  -- model_p - mid
  model_version      TEXT,
  -- bookkeeping
  event_adjacent     INTEGER,               -- 1 if within N s of a discrete event
  data_quality       TEXT                   -- 'OK'|'STALE_CLOCK'|'WIDE_SPREAD'|'NO_BOOK'...
);
CREATE INDEX idx_snap_event_ts ON snapshots(event_id, snapshot_ts);
CREATE INDEX idx_snap_cell ON snapshots(score_state, period, contract);
```

Supporting tables: `events_log` (append-only raw), `trades`, `book_deltas`, `match_events` (goals/cards/shots), `settlements` (final outcome per event_id), `paper_orders`, `paper_fills`, `model_runs`. Store bulk history as Parquet partitioned by date/event for analytics via DuckDB.

`data_quality` is load-bearing: stale clock or no-book rows must be excludable from both signal generation and residual stats.

---

## 8. Backtest methodology (no lookahead)

Lookahead bias is the existential threat here because the signal *is* a timing claim. Rules:

1. **Event-time replay, point-in-time state.** Replay the event log in `local_ts` order. At decision time `t`, the model may use **only** records with `local_ts ≤ t` (not exch_ts — you receive on local clock). No future bars, no end-of-match info, no "current minute" sourced from a record that hadn't arrived.

2. **Feature staleness = real staleness.** If the clock/score feed lagged in production, the backtest must use the lagged value. Never "correct" the clock with knowledge of when the goal actually happened. The recorded feed *is* the ground truth for what was knowable.

3. **Fill model, not mid-fill.** You do not get filled at mid. Model fills against the *recorded* book:
   - Marketable orders fill against resting size at posted prices, walking the book; partial fills if size insufficient.
   - Resting (maker) orders fill only if a later recorded trade crosses your price (and you assume queue priority pessimistically — behind existing size).
   - Apply a **slippage buffer** and a **fill probability** for maker orders; unfilled = no trade (counts against fill rate, §12).

4. **Costs always on.** Subtract Kalshi fees and any maker/taker asymmetry on every simulated fill. Settlement at $1/$0.

5. **Latency.** Insert a configurable decision-to-order latency (e.g. 250–750 ms) between signal and order; the book used for the fill is the book *after* latency, from the recorded stream.

6. **Match-level cross-validation.** Split by **match**, never by row (rows within a match are autocorrelated). Walk-forward by date: fit model params / pick thresholds on past matches, evaluate on strictly later matches. Report per-fold, not pooled, to expose instability.

7. **Multiple-testing discipline.** Every threshold/feature you try is a degree of freedom. Pre-register the primary test (baseline-model draw residual in tied states pre-HT). Treat everything else as exploratory and discount accordingly. Report the number of configurations tried.

8. **Embargo around events.** For the *clean* residual estimate, exclude `event_adjacent` rows (a goal mid-window contaminates both model and market). For the *tradeable* estimate, include them but model the goal-shock loss honestly (§12).

9. **Two PnL accountings:** (a) *mid-to-mid* (theoretical edge, upper bound), (b) *executable* (fill-model + costs). H1 must survive (b), not just (a).

---

## 9. Signal-generation framework

All thresholds in net-of-cost price units (§3.6). Signals are **recommendations to a human operator** in v1, with full rationale.

**Buy DRAW signal** (enter long draw):
```
ENTER_LONG_DRAW if ALL:
  score_state == TIED
  is_active_play == 1            (do not chase into the print at HT itself)
  model_p(DRAW) - best_ask(DRAW) >= required_edge        # net edge exists at executable price
  spread(DRAW) <= max_spread
  depth_ask_3(DRAW) >= min_depth
  data_quality == OK
  time-to-HT within target window  (e.g. minute in [25, 43])  -- primary cell
  residual_zscore (vs cell history) >= z_enter
```

**Sell / take-profit DRAW signal:**
```
EXIT_LONG_DRAW if ANY:
  mid(DRAW) >= entry_px + target_capture        # repricing realized
  is_halftime == 1                              # sell into HT repricing (core thesis exit)
  model_p(DRAW) - mid(DRAW) <= exit_edge        # edge gone / reversed
  time-to-FT inside high-vol restart window      # avoid holding through 2H kickoff
  goal scored OR red card                        # state broke -> exit (see kill switch)
```

**No-trade zone (suppress all signals) if ANY:**
```
spread(DRAW) > max_spread
depth < min_depth
data_quality != OK  (stale clock, no book)
score_state != TIED      # v1 only trades the clean tied-decay case
|residual| < required_edge + costs               # inside noise band
within embargo of a recent goal/card             # let state settle
```

**Forced reassessment triggers** (recompute model + re-evaluate position immediately, off-cadence):
```
goal scored (either side)
red card
period change (HT start, 2H start, FT)
spread widening beyond threshold
large trade prints through the book
clock feed gap / resync
```

**Kill switches** (hard stop, flatten/halt, alert operator):
```
data feed down or clock stale > N s
realized session loss > daily_stop
per-match loss > match_stop
model/market disagreement implausibly large (sanity bound)  -> likely data bug, halt
unexpected settlement / contract halt on exchange
consecutive fill failures (liquidity evaporated)
```

The asymmetry is intentional: **enter only in narrow, clean conditions; exit on a wide range of triggers.** The thesis is about a transient pre-HT window, so holding discipline (especially exiting before/at HT and avoiding the 2H restart) is most of the strategy.

---

## 10. Position sizing

Compute a target size, then take the **min** across all caps. Never auto-exceed; surface the binding constraint to the operator.

1. **Fixed fractional.** `stake = f_fixed · bankroll` (e.g. 0.5–1%). Default, robust, conservative.

2. **Fractional Kelly.** With net edge `b` and win/loss payoffs from the contract, `f_kelly = edge / variance`-style; use a **fraction** (0.1–0.25×) because (a) `p̂` is uncertain, (b) Kelly assumes the true probability — which we *don't* have. Cap at fixed-fractional. Full Kelly is banned (model error makes it ruinous).

3. **Max exposure per match.** Hard cap on total $ across all three contracts of one event (e.g. ≤ 2–3% bankroll). Correlated legs.

4. **Max exposure per state cell.** Cap concurrent exposure across matches in the *same* conditioning cell (e.g. all "tied, pre-HT, strong-fav" positions) — they share the same model risk; if the model is wrong in that cell, they all lose together.

5. **Liquidity-adjusted sizing.** `stake ≤ liquidity_fraction · displayed_depth` (e.g. ≤ 10–20% of top-3 depth) so the fill model's slippage assumption stays valid. Scale down further as spread widens.

```
target = min(
  fixed_fractional(bankroll),
  frac_kelly(p_hat, price, bankroll) ,
  per_match_remaining_cap(event_id),
  per_cell_remaining_cap(cell),
  liquidity_cap(depth, spread)
)
if target < min_clip: target = 0     # don't trade dust
```

---

## 11. Exit logic

The thesis names the exit explicitly: **sell into the halftime draw-price spike.** Codify it and its guards:

- **Sell into HT repricing.** As `minute → 45+stoppage` and at the HT whistle, the draw contract typically jumps (clock decay becomes salient + flow). Pre-stage a scale-out: begin reducing in the final pre-HT minutes; complete exit at/just after HT print. Do **not** assume you can sell the absolute top — model the HT spread widening.
- **Partial profit taking.** Scale out in tranches as `mid` crosses successive targets (e.g. 1/3 at +`c1`, 1/3 at +`c2`, remainder at HT). Reduces dependence on nailing one exit.
- **Stop conditions after goals/red cards.** A goal in a tied match **breaks the thesis** (no longer tied) — exit immediately at the forced-reassessment trigger, accept slippage. A red card changes `λ` sharply — re-evaluate, usually exit.
- **Avoid full exposure through high-volatility restarts.** 2H kickoff and late-game scrambles are high-variance and low-edge for this thesis. Be flat or minimal through 2H restart unless a fresh, clean tied-state signal re-fires.
- **Time stop.** If neither target nor HT reached within max-hold, exit on edge decay.

Every exit logs reason code for attribution (§13).

---

## 12. Evaluation metrics

Split into **model-quality** (is `p̂` trustworthy?) and **strategy** (does it make money net of costs?). Model quality gates strategy — F4.

**Model quality (per state cell, out-of-sample):**
- **Brier score** of `p̂(DRAW)` vs realized outcome; also multiclass Brier over HOME/DRAW/AWAY.
- **Log loss** (penalizes confident errors; sensitive to the tails that matter near FT).
- **Calibration curve** (reliability diagram) per cell + ECE (expected calibration error). *This is the gate.* If `p̂` isn't calibrated in the target cell, the residual is meaningless.

**Strategy (executable, net of costs, match-CV):**
- **Edge captured** = realized PnL vs theoretical mid-to-mid edge (what fraction of the paper edge survived fills/costs).
- **Profit after fees** (expectancy per trade, total, by cell).
- **Max drawdown** + return/DD.
- **Fill rate** = filled / signaled (low fill rate can erase a "profitable" backtest).
- **Goal-shock loss** = conditional loss distribution on trades where a goal/card hit while in position (the fat left tail; report CVaR).
- Supporting: Sharpe/Sortino on per-match PnL, hit rate, avg win/avg loss, turnover, exposure-time.

Report **mid-to-mid vs executable** side by side; the gap is the microstructure tax and is the difference between H0 and H1.

---

## 13. Residual analysis

Core diagnostic. `residual r = p̂(DRAW) − mid(DRAW)`, computed per snapshot, on **clean** (non-event-adjacent, data_quality OK) rows for the unbiased estimate.

**Two questions, kept separate:**
1. *Is the residual real edge or model error?* Requires calibration (§12) in the same cell. Plot residual mean **only** in cells where ECE is small.
2. *Does the residual predict forward repricing?* Correlate `r(t)` with `mid(t+Δ) − mid(t)` for Δ ∈ {30s, 60s, 2m, to-HT}. Positive ⇒ supports H1; ~0/negative ⇒ supports H0.

**Group residuals by (report mean, std, n, forward-move corr, net expectancy for each):**
- **Minute bucket** (e.g. 0–15, 15–30, 30–40, 40–45+, 45–60, 60–75, 75–90+).
- **Score state** (TIED 0-0, TIED 1-1, TIED 2-2+, HOME_LEAD_1, AWAY_LEAD_1, ≥2 lead).
- **Pre-match favorite strength** (pick'em / mild fav / strong fav buckets).
- **First half vs second half.**
- **Halftime** (the HT print itself, isolated).
- **Red-card vs no-red-card.**
- **Low-event vs high-event** (split on shots/SoT/xG rate vs match median).

**Expected signature if H1 is true:** residual is positive (model says draw worth more than market) and predicts positive forward move, concentrated in **TIED + pre-HT + low-event + strong-fav-stalled** cells, and shrinks/reverses elsewhere. **A flat or sign-inconsistent residual surface across cells is evidence for H0** and should kill the project quickly (Appendix B).

Always show **n per cell** and confidence intervals (block-bootstrap by match). Tiny-n cells with huge residuals are the classic overfit mirage.

---

## 14. Minimal Python prototype plan

Phased, each phase independently useful and falsification-capable:

- **P0 — Skeleton & contracts.** Repo, configs, data models (pydantic), event-log read/write, test harness. No live data.
- **P1 — Replay + baseline model.** Ingest a *recorded* sample log (or synthetic + one real match captured manually), implement §4 baseline, compute `p̂` and residual per snapshot. Output residual tables. *First falsification pass on whatever data exists.*
- **P2 — Backtest engine + costs.** Fill model, cost model, match-CV, the two PnL accountings (§8). Run baseline strategy. Produce §12 metrics.
- **P3 — Strong model (5a).** Live-intensity multipliers; compare calibration & log loss vs baseline. Re-run residuals/backtest.
- **P4 — Signal/sizing/exit + paper trading loop.** §9–11 wired to live (or near-live) feed, paper orders only, dashboard (§16e).
- **P5 — Hardening.** Kill switches, data-quality monitors, alerting, reproducibility checks.

Gate between P1→P2→P3: if residual surface is null/inconsistent at P1 with the clean baseline, **stop and report** rather than adding model complexity to manufacture signal.

---

## 15. Recommended libraries

- **Core/numerics:** `numpy`, `scipy` (Poisson/optimization), `pandas` or `polars` (prefer `polars` for speed on snapshot tables).
- **Storage/analytics:** `duckdb` (+ Parquet via `pyarrow`), `sqlite3`/`sqlalchemy` for transactional tables. Local-first, no server.
- **Modeling:** `scikit-learn` (calibration: `CalibratedClassifierCV`, isotonic), `statsmodels` (Poisson GLM, diagnostics), optionally `lightgbm`/`xgboost` for 5b. `scipy.optimize` for Dixon–Coles fit.
- **Validation/metrics:** `scikit-learn` (Brier, log loss), custom calibration/ECE, `matplotlib` for reliability diagrams.
- **Data models/config:** `pydantic` (typed events/snapshots), `pydantic-settings` / `hydra` / plain `yaml` for config.
- **Async/IO (live):** `websockets`/`aiohttp` for Kalshi WS+REST, `httpx`, `tenacity` for retry/backoff.
- **Backtest/orchestration:** custom event-driven engine (don't over-rely on vectorbt/backtrader — they assume bar-based price series, not order-book-fill semantics). `joblib` for parallel match-CV.
- **Dashboard:** `streamlit` (fast research UI) or `rich`/`textual` for a terminal operator console; `plotly` for interactive surfaces.
- **Quality:** `pytest`, `hypothesis` (property tests on the convolution/monotonicity), `ruff`, `mypy`, `pandera`/`pydantic` for data validation.
- **Reproducibility:** `dvc` or just content-hashed Parquet + a run manifest; fixed seeds.

Keep dependencies lean; the convolution and baseline need only numpy/scipy.

---

## 16. Pseudocode

### 16a. Fair value calculation
```python
def fair_value(state: MatchState, params: ModelParams) -> Probs:
    f = max(0.0, (params.T_total - state.minute) / params.T_total)

    if params.mode == "baseline":
        lam_h = params.lambda_home0 * f
        lam_a = params.lambda_away0 * f
    else:  # strong: state-aware intensity, integrated over remaining time
        lam_h, lam_a = integrate_intensity(state, params)  # uses minute/score/cards/shots/xg/momentum

    if state.is_halftime:           # clock paused; no goal flow during the interval
        pass                        # Lambda already reflects remaining *play* time only

    # joint pmf of remaining goals, truncated
    JMAX = 10
    ph = poisson_pmf(range(JMAX+1), lam_h)
    pa = poisson_pmf(range(JMAX+1), lam_a)
    P = outer(ph, pa)
    P = apply_dixon_coles(P, state.score_home, state.score_away, params.rho)  # low-score dependence
    P /= P.sum()

    p_home = p_draw = p_away = 0.0
    for j in range(JMAX+1):
        for k in range(JMAX+1):
            fh, fa = state.score_home + j, state.score_away + k
            w = P[j, k]
            if   fh >  fa: p_home += w
            elif fh == fa: p_draw += w
            else:          p_away += w
    return Probs(home=p_home, draw=p_draw, away=p_away, model_version=params.version)
```

### 16b. Market snapshot recorder
```python
async def snapshot_loop(event_id, book, gamestate, store, cadence_s=7):
    while live(event_id):
        await sleep_until_next_tick(cadence_s)   # or trigger early on forced-reassessment event
        for contract in ("HOME", "DRAW", "AWAY"):
            b = book.top(contract)               # point-in-time best bid/ask/size/depth
            row = Snapshot(
                event_id=event_id, contract=contract,
                snapshot_ts=now(), exch_ts=book.exch_ts(contract),
                match_minute=gamestate.minute, period=gamestate.period,
                is_halftime=gamestate.is_ht, is_active_play=gamestate.active,
                score_home=gamestate.sh, score_away=gamestate.sa,
                score_state=classify_score(gamestate),
                red_home=gamestate.red_h, red_away=gamestate.red_a,
                shots_home=gamestate.shots_h, sot_home=gamestate.sot_h, xg_home=gamestate.xg_h,
                # ... away mirrors, windowed features ...
                best_bid=b.bid, best_ask=b.ask, bid_size=b.bsz, ask_size=b.asz,
                mid=b.mid(), spread=b.spread(), microprice=b.microprice(),
                depth_bid_3=b.depth(3, "bid"), depth_ask_3=b.depth(3, "ask"),
                data_quality=assess_quality(book, gamestate),
                event_adjacent=gamestate.seconds_since_event() < EMBARGO_S,
            )
            probs = fair_value(gamestate.as_state(), MODEL)
            row.model_p = getattr(probs, contract.lower())
            row.residual = row.model_p - row.mid
            row.model_version = probs.model_version
            store.append(row)                    # append-only; also mirror to event log
```

### 16c. Signal engine
```python
def evaluate(row: Snapshot, pos: Position, cfg: Config) -> Signal:
    if not tradable(row, cfg):                   # spread/depth/quality/no-trade-zone
        return Signal.HOLD_OR_FLAT(reason="no_trade_zone")

    net_buy_edge  = row.model_p - row.best_ask - cfg.fees - cfg.slip_buf
    net_sell_edge = row.best_bid - row.model_p - cfg.fees - cfg.slip_buf

    # exits first (risk before opportunity)
    if pos.is_long_draw():
        if row.is_halftime:                  return Signal.SELL(reason="ht_reprice", scale=1.0)
        if goal_or_card(row):                return Signal.SELL(reason="state_broke", scale=1.0)
        if row.mid >= pos.entry_px + cfg.tp: return Signal.SELL(reason="target", scale=cfg.tp_clip)
        if (row.model_p - row.mid) <= cfg.exit_edge: return Signal.SELL(reason="edge_gone")
        if in_2h_restart_window(row):        return Signal.SELL(reason="restart_vol")

    # entries: narrow clean cell only
    if (row.contract == "DRAW" and row.score_state == "TIED" and row.is_active_play
            and in_target_window(row.match_minute, cfg)
            and net_buy_edge >= cfg.required_edge
            and residual_z(row, cfg) >= cfg.z_enter):
        size = position_size(row, pos, cfg)      # §10 min-of-caps
        if size > 0:
            return Signal.BUY(reason="draw_decay", size=size, net_edge=net_buy_edge)

    return Signal.HOLD(reason="inside_band")
```

### 16d. Backtest engine
```python
def backtest(event_log, model, cfg, fill_model, cost_model):
    blotter, positions = Blotter(), {}
    for rec in replay_in_local_ts_order(event_log):   # strict point-in-time
        state = update_state(rec)                      # only info with local_ts <= rec.ts
        if not is_decision_tick(rec, cfg):
            continue
        row = build_snapshot(state)                    # same builder as live (16b)
        row.model_p = getattr(fair_value(state, model), row.contract.lower())
        row.residual = row.model_p - row.mid

        sig = evaluate(row, positions.get(row.key()), cfg)   # same engine as live (16c)
        if sig.is_trade():
            order = make_order(sig, latency=cfg.latency_ms)
            book_after = book_at(event_log, rec.ts + cfg.latency_ms)  # recorded future book, not mid
            fill = fill_model.simulate(order, book_after)             # partials, queue, slippage
            if fill.filled_qty > 0:
                cost = cost_model.fees(fill)
                positions.update(fill); blotter.record(fill, cost, sig.reason)
            blotter.record_signal(sig, filled=fill.filled_qty > 0)   # for fill-rate
    settle(positions, blotter, settlements_from(event_log))          # $1/$0
    return Report(blotter, group_by="match",                         # match-CV, not row
                  metrics=["brier","logloss","calibration","edge_captured",
                           "pnl_after_fees","max_dd","fill_rate","goal_shock_cvar"])
```

### 16e. Dashboard / operator console
```python
def render_dashboard(state, probs, row, signal, risk):
    panel_probabilities(probs)          # HOME/DRAW/AWAY surfaces + model version + calib status
    panel_residual(row.residual, cell=classify_cell(row), ci=block_bootstrap_ci(row))
    panel_market(row.best_bid, row.best_ask, row.spread, row.depth_bid_3, row.depth_ask_3)
    panel_clock(state.minute, state.period, time_to_ht(state))
    panel_signal(signal.action, signal.reason, signal.net_edge, signal.size)
    panel_risk(                          # loud, top of screen
        flags=[f for f in risk.active_flags()],            # stale clock, wide spread, near-event...
        exposure=risk.exposure_by_match_and_cell(),
        kill_switches=risk.kill_switch_status(),
        goal_shock_warning=risk.in_high_vol_window(state),
    )
    panel_attribution(recent_trades_with_reason_codes())
    # operator confirms/cancels; v1 NEVER auto-fires
```

The dashboard's job is **operator utility**: clean probability surfaces, an honest residual with CI and calibration status, explicit risk flags, and execution timing — not a green "BUY" button divorced from uncertainty.

---

## 17. Folder structure (local-first)

```
draw-decay-mispricing-engine/
├── README.md
├── DESIGN.md                      # this document
├── pyproject.toml
├── config/
│   ├── default.yaml               # model params, thresholds, costs, caps
│   ├── costs.yaml                 # fees, slippage buffers, latency
│   └── markets.yaml               # tracked events / contract mappings
├── ddme/
│   ├── __init__.py
│   ├── models/                    # pydantic: Event, Snapshot, Order, Fill, MatchState
│   ├── ingest/
│   │   ├── kalshi_book.py         # order-book WS/REST -> events
│   │   ├── kalshi_trades.py
│   │   └── game_state.py          # score/clock/events feed (or manual entry)
│   ├── eventlog/
│   │   ├── writer.py              # append-only, sequenced
│   │   └── replay.py              # point-in-time replay
│   ├── storage/
│   │   ├── schema.sql
│   │   ├── duckdb_store.py
│   │   └── snapshotter.py         # 16b
│   ├── model/
│   │   ├── poisson.py             # convolution, truncation
│   │   ├── dixon_coles.py
│   │   ├── intensity.py           # baseline + strong (5a), fit routines
│   │   └── fair_value.py          # 16a
│   ├── signal/
│   │   ├── engine.py              # 16c
│   │   ├── sizing.py              # §10
│   │   └── exits.py               # §11
│   ├── backtest/
│   │   ├── engine.py              # 16d
│   │   ├── fill_model.py
│   │   ├── cost_model.py
│   │   └── cv.py                  # match-level walk-forward
│   ├── eval/
│   │   ├── metrics.py             # brier, logloss, edge, dd, fill, goal-shock
│   │   ├── calibration.py         # reliability, ECE
│   │   └── residuals.py           # §13 grouping + bootstrap CIs
│   ├── live/
│   │   ├── paper_broker.py        # simulated execution against live book
│   │   └── runner.py              # live loop, kill switches, monitors
│   ├── dashboard/
│   │   └── app.py                 # 16e (streamlit / textual)
│   └── utils/                     # time, logging, config, retry/backoff
├── data/
│   ├── raw/                       # immutable event logs (ndjson/parquet)
│   ├── processed/                 # snapshots, derived tables (parquet)
│   └── samples/                   # captured sample match(es) for tests
├── notebooks/                     # exploratory residual analysis (read-only on data/)
├── scripts/                       # capture_match.py, run_backtest.py, fit_model.py
├── tests/
│   ├── test_poisson.py            # monotonicity, sum-to-1, decay limits (hypothesis)
│   ├── test_fair_value.py
│   ├── test_no_lookahead.py       # asserts replay never reads future records
│   ├── test_fill_model.py
│   └── test_signal_engine.py
└── reports/                       # generated metrics, calibration plots, residual surfaces
```

Same code path live and backtest: `model/`, `signal/`, `storage/snapshotter.py` are imported by both `live/runner.py` and `backtest/engine.py`.

---

## 18. First-week engineering roadmap

Assumes one engineer; each day ends with something runnable + tested. The week's goal is **a first falsification pass**, not a trading system.

- **Day 1 — Foundations.** Repo per §17, `pyproject`, configs, pydantic models (Event/Snapshot/MatchState/Order/Fill), append-only event-log writer + replay, CI (ruff/mypy/pytest). Test: round-trip an event log.
- **Day 2 — Baseline model.** `poisson.py` + `dixon_coles.py` + `fair_value.py` (16a, baseline). Property tests: probs sum to 1, draw→1 as t→T in tied state, monotonicity. Sanity-plot the decay curve.
- **Day 3 — Data capture.** Kalshi book + trade ingestion writing to the event log; `game_state.py` with feed adapter AND a manual-entry fallback. Capture (or hand-build from the Ivory Coast–Ecuador case + 1–2 others) at least one full match into `data/samples/`. Snapshotter (16b) producing the §7 schema into DuckDB.
- **Day 4 — Residual pass (the first real test).** Compute `p̂`, `mid`, `residual` over captured snapshots. `eval/residuals.py`: group by §13 cells, with n and block-bootstrap CIs. `eval/calibration.py`: reliability + ECE on whatever outcomes exist. **Decision point:** is there a signed, calibrated residual in the tied/pre-HT cell, or is it noise? Write it up either way.
- **Day 5 — Backtest engine + costs.** `backtest/engine.py` (16d) sharing model/signal code, `fill_model.py`, `cost_model.py`, match-CV. Run baseline strategy on samples; produce §12 metrics with mid-to-mid vs executable side by side.
- **Day 6 — Signal/sizing/exits + paper loop.** `signal/engine.py` (16c), `sizing.py`, `exits.py`, `live/paper_broker.py`, `runner.py` with kill switches & data-quality monitors. Minimal dashboard (16e).
- **Day 7 — Harden & report.** No-lookahead test (`test_no_lookahead.py`), goal-shock CVaR, fill-rate, drawdown. Write `reports/week1.md`: does the residual survive costs on the sample, what cells, what n, and **what would falsify it** on more data. Define the data-collection plan for a statistically meaningful sample (this is the real bottleneck — one match proves nothing).

**Honest expectation for end of week 1:** a clean, leakage-safe pipeline and a *preliminary* read on the residual on a tiny sample. Not a verdict. The verdict needs dozens-to-hundreds of matches in the target cell, which is a data-collection project, not a one-week build.

---

## Appendix A — Assumptions & known failure modes

- **The market is not dumb.** Clock decay in tied states is obvious to anyone with a Poisson model; any edge is about *speed of repricing* and *microstructure friction*, and is therefore small, fragile, and possibly already arbitraged. Default prior: H0.
- **Liquidity is the likely killer.** Kalshi soccer in-play depth may be thin; a "profitable" mid-to-mid edge can vanish entirely under realistic fills. Fill rate and depth caps are first-class.
- **Adverse selection.** If you can lift the offer cheaply, ask why it's there — informed flow (someone saw a chance, a sub, body language) may be on the other side. Resting-order fills are adversely selected.
- **Data latency & clock error.** Your clock/score feed lags reality; the exchange may be faster than you. Mis-stamped time is both a leakage risk and a real edge-eraser.
- **Goal-shock tail.** A single goal in a tied position is a large, abrupt loss; the strategy's PnL is left-skewed. CVaR and hard exits matter more than average edge.
- **Overfitting the cells.** With ~7 minute buckets × ~6 score states × 3 fav strengths × halves × cards × event-level, you have hundreds of cells; some *will* show big residuals by chance. Block-bootstrap, match-CV, and pre-registration are mandatory.
- **Survivorship / selection in case study.** The Ivory Coast–Ecuador anecdote is one realization that worked; it is a hypothesis source, not evidence.

## Appendix B — "Kill the hypothesis fast" checklist

Run these in order; stop at the first failure and report.
1. Is the baseline model **calibrated** in the tied/pre-HT cell (ECE small)? If no → residual is model error, not edge. **Stop.**
2. Is the residual **signed and stable** across matches (not driven by 1–2)? Match-CV / bootstrap. If no → **stop.**
3. Does residual sign **predict forward mid move** in-cell? If no → H0. **Stop.**
4. Does the edge **survive the fill model + fees + slippage + latency**? If no → not tradeable. **Stop.**
5. Is there **enough liquidity** to size meaningfully without moving the market past the edge? If no → not tradeable. **Stop.**
6. Does it **persist out-of-sample / forward** on new matches? If no → **stop.**

Only if all six pass does the operator-assist paper system earn the right to keep running.

## Appendix C — Glossary

- **Fair value (prob):** model's estimate `p̂` of the contract settling at $1.
- **Mid:** `(best_bid + best_ask)/2`. **Microprice:** size-weighted mid.
- **Residual:** `p̂(DRAW) − mid(DRAW)`; the central diagnostic.
- **Edge (net):** model fair value minus the *executable* price minus all costs.
- **Slippage:** difference between expected and realized fill price.
- **Fill rate:** fraction of signals that actually execute.
- **Calibration:** agreement between predicted probabilities and observed frequencies.
- **Goal-shock loss:** loss incurred when a goal/card breaks the position's state thesis.
- **Mid-to-mid PnL:** idealized PnL ignoring spread/fills — an upper bound, never tradeable.

---

*This is a research instrument designed to disprove its own premise cheaply. Treat a positive result with suspicion until it survives Appendix B on out-of-sample matches, net of all costs. Paper-trade only.*
