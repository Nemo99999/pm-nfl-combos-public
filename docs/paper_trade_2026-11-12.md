# Paper trade, WAS @ NYG (2026-11-12, 8:15 pm ET), settled 2026-11-13

Rules frozen before kickoff: `configs/paper/paper_2026-11-12_WAS_NYG.json` (commit 13033fb,
22:16 UTC; kickoff 01:15 UTC). Copy the top 2 / top 15 NFL combo makers picked on weeks 1-3, on
all-NFL YES combos with every leg pregame or at halftime, real fills only (a later request on the
same combo must have taken our quote at the maker's price). Watcher: `src/live/paper_watch.py`,
22:00-05:30 UTC; raw logs in `data/live/paper_2026-11-12_WAS_NYG/`. Nothing was sent to Polymarket.

## Result
| Book | Signals (maker fills on tradable combos) | Paper fills | Settled P&L ($10 risked per fill) | Open |
|---|---|---|---|---|
| Top 2 (Vijay's dual wallets) | 0 | 0 | $0 | 0 |
| Top 15 | 44 | 0 | $0 | 0 |
| Every maker (baseline) | 147 | 3 | +$1.38 on $21.36 | 0 |

Our wallets never traded: neither picked book got a single real fill. 2 of the top-15 signals were
followed by a later request on the same combo, and both times other makers quoted better prices.

Baseline paper fills:
| Signal -> later request (UTC) | Combo | YES price | Outcome | P&L on $10 risked |
|---|---|---|---|---|
| 22:02 -> 22:02 | NYG +3.5 and Over 36.5 | 45.6 c | YES won (NYG covered, 45 points) | -$1.36 (the later request had room for $1.36 only) |
| 22:41 -> 22:45 | 10-leg Sunday/Monday moneyline parlay | 2.9 c | YES lost (a leg lost on Sunday) | +$0.30 |
| 00:21 -> 00:26 | Nabers over 59.5 rec. yds and Likely anytime TD | 19.6 c | YES lost (Nabers under) | +$2.44 |

Re-scored 2026-11-17 with `python -m src.live.score_paper configs/paper/paper_2026-11-12_WAS_NYG.json --stake 10 --bankroll 1000`:
the parlay settled, and the first fill's stake is now capped at the room its later request had (the first scoring
risked the full $10 there, -$10.00).

## Process checks
- 119 all-NFL combo requests seen (113 pregame, 1 at halftime, 5 with a live leg), 2,644 combo
  requests in all. Requests reached the log a median 35 s after their block (90th percentile 62 s).
- Halftime came from Polymarket's game feed (`period` = `HT`, 02:37 UTC at 10-7); only one all-NFL
  combo traded during it. No all-NFL combos traded while the game was live.
- Two container restarts (00:36 and 03:08 UTC) stopped the watcher for about a minute each; it
  resumed from its saved block, so no block was skipped.
- One game, one evening: a dry run of the process, not evidence about an edge.
