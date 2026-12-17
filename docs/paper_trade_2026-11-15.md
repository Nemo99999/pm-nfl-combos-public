# Paper trade, NFL week 10 (2026-11-14 to 2026-11-16), scored 2026-11-16

Rules frozen before the watch window: `configs/paper/paper_2026-11-15_NFL_week10.json` (commit 4416735,
2026-11-14 04:19 UTC; first kickoff 2026-11-15 14:30 UTC). Universe and fill rule are those of the
2026-11-12 paper trade: all-NFL YES combos with every leg pregame or at halftime (Polymarket game
feed `period` = `HT`), real fills only (the first later tradable request on the same combo must have
makers who sold YES above the signal's price). Seven books, decided before the window:

| Book | Signal = a maker fill where |
|---|---|
| top2 / top15 | the maker is in Vijay's top 2 / the top 15 picked on NFL weeks 1-3 (same lists as 2026-11-12) |
| longshot_lt10c | YES price P < 10c, any maker |
| legs_8plus | 8 or more legs, any maker |
| stake_500plus / stake_1000plus | maker's money at risk S x (1-P) >= $500 / $1,000, any maker |
| every_maker | any maker (baseline) |

Sizing: $10,000 bankroll, $50 at risk per paper fill (less if the later request had less room), at
most $2,000 of new risk per book per week, in time order. Also shown without the weekly cap
(every paper fill at $50), the larger sample. Scoring: `python -m src.live.score_paper
configs/paper/paper_2026-11-15_NFL_week10.json`; per-fill and per-book tables in
`data/live/paper_2026-11-15_NFL_week10/scored_{fills,books}.csv`. Nothing was sent to Polymarket.

## Result (P&L = stake x (P - YES settlement) / (1 - P))
| Book | Paper fills (combos, makers) | With $2,000 weekly cap: P&L on $ risked | Return | No cap: P&L on $ risked | Return | Fills won |
|---|---|---|---|---|---|---|
| Top 2 | 0 | - | - | - | - | - |
| Top 15 | 75 (48, 8) | -$625 on $2,000 | -31.2% | -$641 on $2,684 | -23.9% | 48 / 75 |
| Long-shot < 10c | 125 (24, 30) | -$29 on $2,000 | -1.4% | +$5 on $4,395 | +0.1% | 113 / 125 |
| 8+ legs | 18 (9, 13) | +$17 on $654 | +2.6% | same | +2.6% | 18 / 18 |
| $500+ stakes | 17 (10, 9) | -$539 on $796 | -67.7% | same | -67.7% | 5 / 17 |
| $1,000+ stakes | 14 (8, 8) | -$489 on $693 | -70.6% | same | -70.6% | 4 / 14 |
| Every maker | 482 (107, 56) | -$397 on $2,000 | -19.9% | -$7,806 on $15,906 | -49.1% | all 482 settled |

All paper fills were pregame. Every fill has now settled (re-scored 2026-11-17 after Monday night).

What it shows, for one weekend:
- Requesters won. 89% of the fills priced 30-60c had their combo come in; every fill on the two combos above 60c
  lost. One 2-leg BUF/JAX combo alone took 62 every-maker fills (-$2,629 uncapped). Fills on the same
  combo and the same few games move together, so the effective sample is a handful of game outcomes,
  not 482 bets.
- The long-shot and 8+ leg books were near break-even again (as on weeks 4-9 in the backtest:
  -1.4% and +1.4%): many small wins, no edge.
- The big-stake books lost most of what they risked: they copied large maker sells on combos that hit.
- Top 2 never traded; top 15 lost more than the baseline with the cap.
- This is one weekend and seven books checked at once; none of it is evidence of an edge either way.

## Process checks
- The watcher ran 04:19 Sat - 05:30 Mon UTC and stopped at the end of its window. The container was
  recycled while the session was idle, so it was down Sat 04:26-13:07, Sat 15:03-22:07, Sat 22:11 -
  Sun 07:08 and Sun 07:12-13:35; each restart read every missed block, and all game-day hours
  (from 13:35 Sun, an hour before the first kickoff) were covered live. No errors were logged.
- 2,149 all-NFL combo requests seen (1,618 tradable); requests reached the log a median 39 s after
  their block (90th percentile 64 s) when live.
- Halftime came from the game feed for all 12 games (11-15 minutes each). 13 tradable requests (23
  maker fills, 6 of them top-15) traded while a game was at halftime; every one fell inside a logged
  `HT` window. None became a paper fill: no later request on the same combo arrived before play resumed.
- Leg results: a fresh Polymarket token lookup (72 leg tokens; 70 resolved), spot-checked against the
  final scores (DET 35-10 NE, KC over ATL, CIN over PIT).
