# Correlation-aware pricing of Polymarket NFL combos

Course project (Sunney, Vijay, Chima). Are Polymarket NFL combo (parlay) prices mispriced
relative to fair values, and can a football-specific correlation model profit as a market maker
or as a taker? A negative result is a valid finding.

> **Public snapshot (Dec 2026).** Code and results as of the final report: frozen results for NFL 2026 weeks 1-10 are in
> `docs/frozen/` (rule `nfl|top 5|pregame|$100-500|any|any`). Raw and processed data are not included; `scripts/season_download.sh`
> rebuilds them from Polygon (needs `ALCHEMY_API_KEY` in a local `.env`, never committed).

## Data
| Source | What | Module |
|---|---|---|
| Polygon chain (Alchemy RPC) | every combo RFQ fill: price, size, fee, wallets, legs | `src/ingest/chain.py` |
| Polymarket Data + Gamma APIs | leg -> market, outcome, line, resolution | `src/ingest/combo_legs.py` |
| Polymarket CLOB price history | 1-minute leg prices | `src/ingest/leg_prices.py` |
| nflverse (`nflreadpy`) | schedules, play-by-play, player stats, rosters 2018-2026 | `src/ingest/nflverse.py` |
| Wikipedia + Open-Meteo | stadium coordinates, kickoff weather | `src/ingest/weather.py` |

Details, coverage, gaps and refresh steps: `docs/data_sources.md`. Every assumption (fees, fill
rules, timestamp alignment, leg matching): `docs/assumptions.md`.

## Reproduce
```bash
make setup                      # venv + pinned dependencies
make fetch-raw                  # raw chain shards from the raw-data branch (no API key needed)
.venv/bin/python -m src.ingest.nflverse
.venv/bin/python -m src.ingest.weather
make processed                  # decode chain shards, resolve legs
.venv/bin/python -m src.ingest.leg_prices
.venv/bin/python -m src.features.combo_table
.venv/bin/python -m src.models.correlations
make test
.venv/bin/python -m src.eval.baseline && .venv/bin/python -m src.eval.plots   # -> reports/
```
Downloading new chain days needs `ALCHEMY_API_KEY` in `.env` (never committed):
`scripts/season_download.sh` downloads week by week and archives each finished week to the
`raw-data` branch. Clone code only with `git clone --single-branch --branch main <repo>`.

## Layout
`src/ingest` one module per source · `src/features` combo trade table · `src/models` leg
correlations · `src/eval` baseline metrics and figures · `tests` decoding and no-lookahead
checks · `src/backtest` shadow market maker · `docs` sources, assumptions, shadow-maker design and results.

## Edge test: our NFL models vs Polymarket prices
Do calibrated win-probability, total and player-prop models beat Polymarket moneyline, total and
prop markets net of fees and spread? **Result (2026 weeks 1-7): no edge distinguishable from
zero in any family; props ran in Mode A.** Report: `docs/edge_test_report.md`; data inventory
and checks: `docs/edge_test_step0.md`; settings: `configs/edge_test.yaml`.
Run everything: `scripts/edge_test.sh`.

```mermaid
flowchart LR
  NV[nflverse 2015-2026<br/>pbp, schedules, rosters,<br/>injuries, depth charts, snaps] --> GF[game_features<br/>Elo, EPA, expected QB, injuries]
  NV --> PF[player_features<br/>candidates incl. DNP, shrunk usage]
  GF --> WP[win prob<br/>LightGBM margin]
  GF --> TOT[totals<br/>ridge / quantile]
  PF --> PR[props<br/>P plays x NB / quantile]
  GM[Polymarket Gamma<br/>NFL market catalogue] --> S0
  PFL[PendulumFlow v3 books<br/>+ own snapshots wk 8+] --> S0{Step 0 inventory<br/>mode decision}
  S0 -->|game level ON| MP[market prep<br/>books at kickoff -24h/-6h/-1h/-15m, 30 s lag,<br/>walk the book for $100, listed fees]
  S0 -->|props Mode A| MP
  S0 -->|props Mode B| MB[models only:<br/>no prop market comparison]
  WP --> MP
  TOT --> MP
  PR --> MP
  PR --> MB
  MP --> CMP[comparison<br/>model vs mid, paper taker,<br/>game-clustered CIs, mid+noise control]
  CMP --> REP[docs/edge_test_report.md]
```

Assumptions: `docs/assumptions.md` #23-27 (source, decision-time book state, usable book, fees,
prop voids); team decisions on fills, latency and fees: `docs/decisions.md` #18.

## Milestone II status (in progress)
- Correlation-aware pricer: Gaussian copula over 62 game/player variables estimated on
  nflverse 2018-2025, pregame player roles, leg -> variable mapping (`src/models/`, `src/pricing/`).
- Evaluation vs market and independence, and shadow maker with copula quotes:
  `docs/milestone2.md`. Key caveat: Polymarket player-prop prices are not reliable
  probabilities (`docs/assumptions.md` #20).
- Team inputs behind every result: `docs/decisions.md`.

## Milestone I status
- Combo table: one row per RFQ settlement with requester and market-maker fills, fees (protocol
  vs builder), every leg with its price at trade time (>= 60 s old), and settlement.
- Independence baseline and requester/maker P&L after fees with game-day bootstrap CIs
  (`reports/baseline_*.csv`, `reports/*.png`).
- First same-game correlation table from nflverse 2018-2025 (`docs/tables/leg_correlations.csv`).
- Results write-up: `docs/milestone1.md` (tables in `docs/tables/`, figures in `docs/figures/`).
- Key caveat: realised P&L is driven by a few heavily reused legs, so the effective sample size
  is games, not trades (`docs/assumptions.md` #19).
