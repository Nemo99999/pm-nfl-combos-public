# Copy trading and halftime strategies (2026 weeks 1-9, results 2026-11-11)

Question: if our own models show no edge, can we profit by copying the most profitable wallets,
or by trading / making markets at halftime when no plays happen? **Answer: no strategy shows an
edge distinguishable from zero.** Selection uses weeks 1-5 only; scoring uses weeks 6-9 (week 9
added 2026-11-11; weeks 1-5 selection and every threshold unchanged). CIs (95%) resample games
(combos: game days). Reproduce: `scripts/copy_trading_test.py`,
`python -m src.ingest.nfl_trades && python -m src.eval.copy_trading_markets`,
`python -m src.ingest.mirror_books --mode halftime && python -m src.eval.halftime`.

**Week 9 was an outlier for favorites**: by nflverse closing spreads, favorites won 14 of 15 games
(no earlier week above 12 of 16). Combo requesters mostly buy favorites, so week 9 flips the
combo results: requesters +106% ROI that week, makers lose. Results held to settlement swing with
this; that is noise in favorites' results, not skill.

## Data
- Combo wallets: on-chain RFQ fills (requesters and makers), all-NFL combos, through 2026-11-10.
- Single-market wallets: Polymarket Data API v2 `/v2/trades` with both sides of every fill for every
  NFL market with >= $100 volume (1.97M fill sides, 30,434 wallets, 136 games). Summed taker shares
  equal Gamma's market volume in every game of weeks 1-9 (complete).
- Halftime: windows from nflverse play-by-play wall-clock times (all 136 games, median 14 min);
  order books from the PendulumFlow archive, game-line markets, 20 min before to 15 min after
  halftime. Hours to 2026-10-30T18 come from its v3 files, later hours from v3.1 (checked against v3
  on an overlap hour: identical rows and books; `docs/data_sources.md`).

## Copy trading
Copy price = the wallet's own price (an upper bound: a copier trades after them), plus taker fee.

| Strategy (weeks 6-9) | Copies | ROI | 95% CI |
|---|---|---|---|
| Combo requesters, top 10 by weeks 1-5 ROI | 79 | +55% | -66% .. +224% |
| Combo requesters, all 59 active | 692 | +41% | -23% .. +153% |
| Combo makers, top 10 by P&L (taking their side) | 2,506 | +0.5% | -8.8% .. +7.8% |
| Combo makers, all | 16,126 | -8.1% | -26.5% .. +7.1% |
| Single markets pregame, top 25 by P&L | 1,684 | -5.4% | -11.6% .. +1.7% |
| Single markets pregame, top 100 by P&L | 5,894 | -2.3% | -7.2% .. +2.9% |
| Single markets pregame, every wallet | 79,962 | +2.1% | -1.4% .. +5.8% |
| Same, 2 cents worse entry | 79,962 | -5.1% | -7.9% .. -2.3% |

- **No persistence.** Rank correlation of wallet ROI between weeks 1-5 and 6-9: combo requesters
  -0.05, combo makers +0.20, single-market wallets -0.02 (dollar P&L +0.03).
- Weeks 6-8 alone (2026-11-05 run): combo requesters top 10 -54%, all -23% (CI -41% .. -8%);
  combo makers top 10 +9.4%, all +6.3%. Adding one favorites-heavy week reverses both signs, which
  is the point: these are season-luck swings, not wallet skill.
- Combo makers' top 10 beat other makers by +10 points (CI -3 .. +24). A maker's side cannot be
  copied after the fact (combo positions do not trade on a book): it means quoting RFQs, which the
  shadow maker already tested.
- "Top 10 by ROI" in single markets (+41% on 89 copies, CI -20% .. +106%) is a handful of long
  shots (earlier: one wallet's four bets at 4-10 cents); top 10 by P&L is -4.7%.

## Halftime
| 14-minute window (medians over 136 games) | Moneyline spread | Mid move | Largest 1-min move | Taker $ | Taker trades |
|---|---|---|---|---|---|
| Late Q2 | 1 c | 5.0 c | 5 c | $10.0k | 33 |
| **Halftime** | 1 c | **0 c** | 0.05 c | **$2.9k** | 13 |
| Early Q3 | 1 c | 4.9 c | 5 c | $13.7k | 35 |

- **Taking with our in-play model** (second-half kickoff state, moneyline at halftime + 2 min):
  log loss 0.515 vs the mid's 0.508 (112 games): the market is at least as accurate. Paper taker
  +11% at a 2-cent margin, CI -20% .. +45% (67 trades): not distinguishable from zero.
  (Weeks 6-8 run: 0.533 vs 0.528, +22%, CI -12% .. +59%.)
- **Market making** ($500 a side at mid -/+ 1-3 cents, halftime + 1 min to the 2H kickoff): almost
  nothing fills. Books are already 1 cent wide, so quotes 1 cent or more from the mid sit behind the
  touch and only ~13 taker trades happen per halftime. Best case (1 cent, fill on touch): $173 over
  113 games marked at the 2H kickoff (0.15% of quoted capital); strict fills: ~$1. Held to
  settlement the touch case shows +4.0% (CI -1.9% .. +11.5%): directional luck from the open
  inventory (week 9), not spread capture.
- **Copying halftime bets** (weeks 1-5 select, 6-9 score): every point ROI is positive, but so is
  copying *every* wallet (+14%; every maker +31%), selected groups do not beat it (top 10 makers
  +17%, top 50 makers +30%), all CIs include zero, and 1 cent of slippage roughly halves every figure.

## Vijay's halftime MM-copy research (docs/halftime_copy/, reviewed 2026-11-10)
- His report recommends no deployment. Its exact-quote repost test fills 3 of 151 signals (+$35):
  a combo is rarely requested again within the same halftime.
- The "assume fill" variant (+14.7% on weeks 6-8) selects wallets with `load_wallet_stats()`,
  which is computed over all weeks: e.g. wallet 0x07db has 3 halftime fills in weeks 1-3 (below
  the >= 5 rule) but 29 in the season table, and is selected. Applying the same rules to weeks 1-3
  stats only gives weeks 4-5 +2.6% and weeks 6-8 -6.1% (CI -32% .. +45%); every maker, no
  selection: -8.9%. (His later pregame/idle-window study, `docs/pregame_copy/`, computes wallet
  stats on weeks 1-3 only; not reviewed here.)

## Caveats
- Four evaluation weeks; effective sample is games (57-113) or game days (29).
- Copying at the copied wallet's own price, and halftime fills on touch, are upper bounds.
- Many strategy x group x slippage cells were tested; isolated significant cells are expected by chance.
