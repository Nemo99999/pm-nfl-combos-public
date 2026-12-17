# Do our NFL models beat Polymarket? Edge test, 2026 weeks 1-7

**Answer: no edge distinguishable from zero in any market family.** The models are
well calibrated and beat simple baselines, but against executable Polymarket prices (net of
fees and the spread) every paper-trading result has a 95% confidence interval that includes
zero, except two prop stats that point in opposite directions and are explained by
concentration and multiple testing (section 5). **Props ran in Mode A** (enough books with
settlement); prop conclusions carry the same "not distinguishable from zero" verdict.

Reproduce: `scripts/edge_test.sh` (honours the mode flags in `configs/edge_test.yaml`).
Inventory and data checks: `docs/edge_test_step0.md`. Team decisions: `docs/decisions.md` #14-18.

## 1. Setup
| Item | Choice |
|---|---|
| Test period | 2026 weeks 1-7: 107 games, 24,462 markets, 506 players (all settled) |
| Training | nflverse 2016-2025 only (walk-forward by season; primary models chosen on 2021-2025, never on 2026) |
| Decision times | kickoff - 24 h, 6 h, 1 h (primary), 15 min; book state 30 s before (team decision) |
| Order books | PendulumFlow v3 archive, rebuilt from full snapshots + price changes; checked against our own live snapshots (100% top-of-book match) |
| Execution | $100 per bet, filled level by level from the ask side; skipped if the book holds less (team decision) |
| Fees | each market's listed taker rate x p(1-p) per share (0.05 week 1, 0 most of weeks 2-3, 0.03 from week 4), no rebates (team decision) |
| Rule | buy the side whose model probability exceeds the all-in cost per share by more than a margin; margins 0-10 cents reported, not tuned |
| Control | logit(mid) + N(0, 0.2) traded the same way; it should lose roughly the spread and fees |
| CIs | 95%, resampling whole games (2,000 reps) |

Models (all pregame, features from before kickoff only; leakage tests in `tests/`):
- **Win probability:** LightGBM on the point margin (Elo, team EPA, expected-QB rating from depth
  charts + injury report, rest, injuries). Log loss 2021-2025: 0.628 vs the closing line's 0.610.
- **Totals:** ridge regression with normal errors (no weather: only observed weather exists, which
  would be lookahead). CRPS 7.62 vs closing line 7.41.
- **Props:** P(plays) x P(stat > line | plays); negative binomial for counts (dispersion by snap
  share), quantile LightGBM for yardage. Beats season-average and position x depth-rank baselines
  on every stat (e.g. receiving yards > 49.5: log loss 0.245 vs 0.275).
- In-play win probability was also built (log loss 0.476 vs nflfastR `wp` 0.492) but not traded:
  in-play extension was not approved.

## 2. Accuracy: model vs market mid at kickoff - 1 h
One token per market (home team, Over, Yes); log loss, lower is better.

| Family | Markets | Games | Model | Mid | Model - mid (95% CI) |
|---|---|---|---|---|---|
| Moneyline | 106 | 106 | 0.680 | **0.660** | +0.020 (-0.018, +0.056) |
| Totals (all alternate lines) | 2,724 | 107 | 0.520 | **0.504** | +0.015 (-0.009, +0.039) |
| Anytime TD | 1,530 | 105 | **0.408** | 0.455 | -0.047 (-0.065, -0.030) |
| Receptions | 2,603 | 105 | **0.610** | 0.686 | -0.076 (-0.101, -0.053) |
| Receiving yards | 3,801 | 106 | **0.600** | 0.679 | -0.079 (-0.099, -0.059) |
| Rushing yards | 1,782 | 100 | **0.617** | 0.663 | -0.046 (-0.071, -0.020) |
| Passing yards | 1,130 | 96 | **0.505** | 0.675 | -0.170 (-0.212, -0.128) |
| Passing TDs | 540 | 92 | **0.463** | 0.606 | -0.144 (-0.182, -0.103) |

On game lines the market mid is at least as accurate as our model. On props our model is far
more accurate than the **mid**, but prop mids are midpoints of wide books (median spread ~6 cents
on usable books, 30+ cents on many others) and are not tradeable; the ask is what counts
(section 3). Calibration: `docs/figures/calibration_model_vs_mid.png`.

## 3. Paper taker P&L (kickoff - 1 h, margin 2 cents, net of fees and spread)
| Family | Trades | Games | ROI | 95% CI | Control ROI |
|---|---|---|---|---|---|
| Moneyline | 77 | 77 | +11.2% | -20.5% .. +45.6% | +10.8% (40 trades) |
| Totals | 1,287 | 96 | -3.0% | -33.3% .. +28.2% | -2.9% |
| Props, all stats pooled | 886 | 99 (230 players) | +0.1% | -14.3% .. +15.0% | -4.9% |
| Anytime TD | 301 | 88 | -9.7% | -21.8% .. +2.6% | +11.2% |
| Receptions | 202 | 68 | +20.9% | -3.8% .. +45.4% | -29.3% |
| Receiving yards | 170 | 62 | -0.9% | -32.6% .. +33.1% | -16.1% |
| Rushing yards | 110 | 57 | **-30.4%** | -54.1% .. -3.2% | -31.2% |
| Passing yards | 56 | 26 | **+41.8%** | +3.6% .. +84.0% | -18.8% |
| Passing TDs | 25 | 18 | +15.4% | -41.5% .. +76.0% | -46.8% |

Same picture at every decision time and margin: moneyline +11..+14%, totals -11..+3%, props
pooled -5..+10% at 2 cents; no moneyline or totals interval (4 times x 7 margins) excludes zero (`docs/figures/taker_roi_vs_margin.png`,
`docs/tables/edge_taker_pnl.csv`). Props by ask depth (margin 2 c, all offsets): $100-500: +4.7%;
$500-5k: +4.5%; >= $5k: -9.0%: no sign that thin books are where an edge hides.

## 4. Sanity checks
- **Control:** mid + noise does not make money (props -4.9%, totals -2.9%; moneyline +10.8% on
  40 trades with a CI spanning zero), as expected.
- **Settlement:** every traded prop's settlement was rechecked against nflverse stats: 100% agree,
  including inactive players resolving Over/Yes as a loss.
- **Books:** rebuilt books equal our own live snapshots (best bid/ask 1,538/1,538; full depth 99.6%).

## 5. Why the two "significant" prop results are not evidence of edge
- **Passing yards (+42%)** comes from three quarterbacks (Bryce Young, Deshaun Watson, Matthew
  Stafford): more than 100% of the profit, over several alternate lines each (one bet in
  practice). It buys Overs at ~0.45 in books with ~36-cent spreads. In 2026, Overs hit more often
  than **both** our model and the market expected (calibration plot: both above the diagonal), a
  season-level shift rather than model skill.
- **Rushing yards (-30%)** is a loss of similar size in the other direction.
- With 9 prop stats x 7 margins x 4 decision times, one or two intervals excluding zero in each
  direction is what chance produces.

## 6. Limitations and assumptions
- **Sample:** 107 games (7 weeks); totals and props are many correlated markets per game, so the
  effective sample is games. CIs are wide: a true edge of +5-10% could not be detected.
- **Fills:** we take visible asks at the decision time; no queue position, no price impact beyond
  walking the book, no adverse selection from being picked off (taker only, so limited).
- **Unmatched markets:** 2,672 prop tokens (~5%) not traded: rookies before their first game, name
  variants ("Hollywood Brown"), and QB touchdown-scorer props (not modelled).
- **Model probabilities** are fixed at kickoff - 24 h (depth chart >= 24 h old, injury report of the
  week); late inactives are not used, which handicaps the model near kickoff.
- **Weather** excluded from traded models (only observed weather available).
- **Book gaps:** a token with no full book snapshot in the two hours before a decision time has no
  quote and is skipped (mostly thin props and the -6 h time on quiet mornings).
- All assumptions: `docs/assumptions.md` #23-27; data limitations: `docs/data_sources.md` §7-10.

## 7. What would change the conclusion
More weeks (the weekly job and our own book snapshots extend the test automatically), late
injury/inactive information near kickoff, and forecasts instead of observed weather.
