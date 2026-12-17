# Decision log: team inputs and how they shaped the results

Every result in this repo depends on choices. This log separates **inputs from the team**
(Sunney, in the Claude Code session) from **analyst defaults** (choices made while building,
documented so they can be challenged). Dates are 2026 (UTC).

## A. Team inputs
| # | Date | Input (paraphrased; quotes where short) | What it changed | Where it shows up |
|---|---|---|---|---|
| 1 | 10-27 | Project brief: goals, data sources (nflverse, Open-Meteo, pmxt, Dune), repo layout, milestones, rules (no lookahead, time-based splits, honest negative results, assume a bug if too good, log every assumption) | Defines the whole project and the checks run throughout | `README.md`, `docs/assumptions.md`, `tests/` |
| 2 | 10-27 | Opened network access ("ok try now") | Polymarket, Dune docs, Open-Meteo reachable | `docs/data_sources.md` |
| 3 | 10-27 | "free plan doesn't include data export" (Dune) | Dune dropped as a data source; combo trades are decoded from Polygon instead | `src/ingest/chain.py` |
| 4 | 10-27 | Use an Alchemy key in `.env` | Free-tier RPC: 10-block log limit, so trades are found via the transfers API and receipts | `src/ingest/rpc.py`, `configs/chain.yaml` |
| 5 | 10-27 | Option A (download every receipt); raw data to storage | Full on-chain history; the shared Google Drive connector was not used | `scripts/season_download.sh` |
| 6 | 10-27 | "go with the github repo" (Nemo99999/pm-nfl-combos) | Code on `main`; raw shards on the `raw-data` branch (GitHub releases are blocked from this session) | `src/ingest/raw_release.py`, `make fetch-raw` |
| 7 | 10-28 | "yes" to the overnight plan | First correlation table, baseline reruns per week, Open-Meteo retry, multi-maker fill-rule draft | `src/models/correlations.py`, `docs/shadow_maker.md` |
| 8 | 10-28 | Allowed `en.wikipedia.org` | Stadium coordinates from Wikipedia (no hand-typed coordinates) | `src/ingest/weather.py` |
| 9 | 10-28 | "yes do it all please" (finish the download to Sep 1) | Full season 2026-09-01..10-27: 469k settlements, NFL weeks 1-7 | `docs/milestone1.md` |
| 10 | 10-29 | "download new weeks"; "don't do mixed combos yet" | Weekly scheduled download (Wednesdays 09:40 UTC); universe stays **all-NFL combos** (15.8k trades; 15.6k mixed NFL+other-sport trades excluded) | all results |
| 11 | 10-29 | Shadow maker: "start w/ rule A but note the option for rule B, you choose the best spread, no size limit or cap ..., pregame only for now" | Rule A primary, rule B as sensitivity; spread chosen by us (on train weeks only); **pregame requests only**; uncapped run reported | `src/backtest/shadow_maker.py`, `configs/shadow_maker.yaml` |
| 12 | 10-29 | "cap is $500 per request and $5k per game" | Capped variant: uncapped profits (+$43k / +$11k) became small losses (-$2.0k / -$2.8k); showed the uncapped profit came from a few large positions | `docs/shadow_maker.md` (caps section) |
| 13 | 10-29 | "start milestone II, build the correlation pricer"; "note/highlight all of the inputs I gave" | Copula pricer (this milestone) and this log | `docs/milestone2.md`, this file |
| 14 | 10-29 | New brief (edge test PDF): single-market models vs Polymarket, Step 0 inventory first | pmxt archive ends 2026-08-10, so the PendulumFlow v3 archive is used after independent checks (`docs/edge_test_step0.md`) | `src/ingest/mirror_books.py` |
| 15 | 10-29 | Market data: "Mirror + own collection"; allowed `archive.pmxt.dev`, `r2v2.pmxt.dev`, `archive/dl.pendulumflow.com` | Weeks 1-7 books from the mirror; own snapshots from week 8 | `src/ingest/book_snapshots.py` |
| 16 | 10-29 | Own collection via GitHub Actions | Workflow at kickoff -24h/-6h/-1h/-15min, branch `raw-books` | `.github/workflows/book_snapshots.yml` |
| 17 | 10-29 | "yes please lets build our own model" | Pregame win-prob, totals, in-play WP and prop models (`src/models/`) | `docs/edge_test_report.md` |
| 18 | 10-30 | Fill: walk the book with **$100** per bet (skip if the book holds less); latency **30 s**; fees: **each market's listed taker rate, no rebates** | Edge-test paper P&L | `configs/edge_test.yaml` |
| 19 | 10-30 | "github actions is broken" -> "Claude triggers runs" | GitHub's schedule trigger ran snapshots 2.5-4.5 h late; runs are now started by Claude scheduled tasks via `workflow_dispatch` at each snapshot time | `.github/workflows/book_snapshots.yml` |
| 20 | 10-30 | "can you test the money" on the 10-29 game (CAR@GB) | Same rule, fills and fees on the one game: losses at every decision time | `src/edge/game_check.py` |

## B. Analyst defaults (not team decisions; change them if you disagree)
| Choice | Why | Effect |
|---|---|---|
| Leg probability = Polymarket CLOB price-history point, assumed book midpoint | Only public historical price; no historical order books exist | Reliable for game lines; **not for player props** (assumptions #20) |
| Leg price must be >= 60 s older than the trade | Price-point aggregation window undocumented | Median price age ~90 s; no lookahead |
| Leg-price window kickoff - 7 d .. kickoff + 5 h | Memory/API limits | A few pre-season week-1 combos lack prices |
| P&L only on combos whose legs all resolved | Survivorship: early-decided combos are losers | Small effect; enforced by a test |
| CIs resample whole days (also weeks where shown) | Trades on a day share outcomes | Wider, more honest intervals |
| Shadow maker: spread chosen on train weeks, reported on test weeks | Choosing on the reported weeks overfits | Weeks 1-4 / 5-7 (M I), 1-5 / 6-7 (M II) |
| Caps count a cross-game combo against every game it touches | Conservative exposure | Cross-game volume under caps is small |
| Correlations from completed seasons 2018-2025 only | Nothing from the 2026 evaluation season | No lookahead in the pricer |
| Player roles from current-season usage before the game, last season breaks ties | Week-1 roles; avoids old backups ranking first | Fixed a Sam Howell > Jalen Hurts error |
| Copula shrinkage lambda fitted on weeks 1-5 game-line same-game combos only | Prop prices unreliable | lambda = 1 (no shrinkage) |
