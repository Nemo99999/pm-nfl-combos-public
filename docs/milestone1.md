# Milestone I: data and baseline results (due 2026-10-29)

Data through 2026-10-27 (NFL 2026 weeks 1-7). Reproduce with `make fetch-raw` then
`scripts/rebuild.sh` (see README). Tables: `docs/tables/`; figures: `docs/figures/`.

## 1. What was built
| Item | Where |
|---|---|
| On-chain combo trades (Polygon, decoded from receipts) for every UTC day 2026-09-01..10-27: 469,173 RFQ settlements, 1.19M fills, 328,181 combos | `src/ingest/chain.py`, raw on branch `raw-data` |
| Leg resolution: 1.35M legs, 0 unresolved; 6,286 NFL leg markets | `src/ingest/combo_legs.py` |
| 1-minute leg prices: 62.8M points, 7,254 tokens | `src/ingest/leg_prices.py` |
| nflverse 2018-2026, stadium coordinates (Wikipedia), kickoff weather (Open-Meteo) | `src/ingest/nflverse.py`, `src/ingest/weather.py` |
| Combo table: one row per settlement with requester/maker fills, fees, legs priced at trade time (>= 60 s old), settlement | `src/features/combo_table.py` |
| Independence baseline, P&L, calibration, figures | `src/eval/` |
| First same-game correlation table (nflverse 2018-2025) | `src/models/correlations.py` |
| Tests: decoding against a real receipt, no-lookahead (prices, player roles), P&L survivorship | `tests/` (15 pass) |

Universe for the results below: **all-NFL combos** (every leg an NFL market), 15,804 trades /
$1.75M. Mixed NFL+other-sport combos (15,646 trades) are excluded until non-NFL legs are priced.

## 2. Combo price vs independence fair value
Fair value = product of the legs' own Polymarket prices (assumed book mids) at trade time.

| Legs | Cross-game: median price / indep. FV | n | Same-game: median price / indep. FV | n |
|---|---|---|---|---|
| 2 | 1.025 | 3,636 | 1.095 | 3,206 |
| 3 | 1.045 | 2,528 | 2.92 | 428 |
| 4 | 1.074 | 1,708 | 6.82 | 186 |
| 5+ | 1.155 | 3,740 | 23.6 | 133 |

Pregame vs in-game: cross-game 1.055 vs 1.097; same-game 1.117 vs 1.596.

- **Cross-game** combos (legs in different games, approximately independent) trade 2-16% above
  the independence value, rising with leg count: consistent with a market-maker margin that
  compounds per leg.
- **Same-game** combos trade far above independence. This is expected from positive leg
  correlation (moneyline + spread on the same team: copula rho 0.85-0.89, joint hit rate
  1.5-1.9x independence) and is not by itself evidence of mispricing. Testing that needs the
  correlation-aware pricer (Milestone II).

## 3. Realised P&L after fees (settled trades: every leg resolved)
| | Value |
|---|---|
| Settled all-NFL trades | 15,483 over 54 days |
| Requester stake | $1,732,254 |
| Fees paid (protocol $51,465 + builder $31) | $51,496 (2.97% of stake) |
| Requester P&L | -$577,816 (ROI -33.4%) |
| Market-maker P&L (no maker fees on combos) | +$526,320 |
| Requester ROI 95% CI, game-day bootstrap | -54.9% .. -11.7% |
| Requester ROI 95% CI, week bootstrap (7 weeks) | -55.5% .. -7.0% |

| NFL week | Trades | Stake | Requester ROI | Combo hit rate | Mean price |
|---|---|---|---|---|---|
| 1 | 2,146 | $214,758 | -19.7% | 24.0% | 0.254 |
| 2 | 2,405 | $270,452 | -65.7% | 15.4% | 0.255 |
| 3 | 2,570 | $308,446 | -61.5% | 15.8% | 0.250 |
| 4 | 2,249 | $326,186 | -2.8% | 24.5% | 0.253 |
| 5 | 2,148 | $202,625 | +30.5% | 25.4% | 0.231 |
| 6 | 2,044 | $263,340 | -55.8% | 15.8% | 0.248 |
| 7 | 1,921 | $146,445 | -50.3% | 17.4% | 0.217 |

**How to read this.** Requesters lost in 6 of 7 weeks, far more than fees (3%) and the
cross-game margin (2-16%) explain. Leg prices are not biased (distinct legs: mean price 0.54 vs
realised 0.60), and settlements were checked against nflverse for every moneyline, totals,
spread and yards/receptions leg (all match). The losses come from requesters concentrating on
the same favourites, several of which lost (e.g. Rams 0.86, Colts 0.75, Texans 0.80 in weeks
6-7, each in 300-500 combos). The effective sample is games, not trades, and 7 weeks is too few
to separate a real "heavily backed legs underperform" effect from a bad season for favourites.
**Treat the negative requester ROI as a preliminary pattern, not an established edge.**

## 4. Probability accuracy (settled trades with 0/1 outcome, n = 15,351)
| Predictor | Log loss | Brier | Mean prediction | Hit rate |
|---|---|---|---|---|
| Market combo price | 0.425 | 0.138 | 0.244 | 0.194 |
| Independence FV | 0.433 | 0.138 | 0.214 | 0.194 |

The market price slightly beats independence on log loss. That is the bar a correlation-aware
model must clear.

## 5. First correlation estimates (nflverse 2018-2025)
Kendall-implied Gaussian-copula rho, all teams unless noted (`docs/tables/leg_correlations.csv`):
team win + covers spread 0.85; team win + team points 0.68; QB1 pass yards + WR1 receiving
yards 0.46; game total + QB1 pass yards 0.42; team win + RB1 rush yards 0.37; game over + QB1
pass yards 0.35; win + game over approximately 0 (favourite or underdog side). Player roles
are chosen from earlier weeks only.

## 6. Open issues
1. **Shadow market maker** not built yet: 48% of RFQs fill from 2+ maker quotes at different
   prices; draft fill rule in `docs/shadow_maker.md` awaits team review.
2. Mixed (NFL + other sport) combos excluded; would add 15,646 trades.
3. Leg prices are inferred book mids (not documented); no historical order books exist, so
   spreads/depth at trade time are unknown.
4. Only filled RFQs are observable (no losing quotes or declined requests).
5. P&L inference needs more weeks; extend the download as the season continues.
6. Trades more than 7 days before kickoff have no leg price (window), so a few pre-season
   week-1 combos lack an independence value.

## Post-milestone note (2026-10-29)
Milestone II found that Polymarket price history for **player-prop legs** is not a reliable
probability (prop "Over" legs priced 0.37 win 60%; `docs/assumptions.md` #20). Independence
values in section 2 for combos containing props are therefore biased low; game-line results are
unaffected.
