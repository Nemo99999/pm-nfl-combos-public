# Copying top combo makers during stoppages: NFL and NBA (results 2026-11-12)

Question: does Vijay's maker-follow method (pick makers on early weeks, then take the same side as
their later fills, `src/research/pregame_copy`) work when restricted to stoppages, i.e. NFL quarter
breaks and two-minute warnings, NBA quarter breaks and timeouts, and halftime in both?
**Answer: stoppages hold ~1% of combo requests; no stoppage window shows an edge distinguishable from
zero, and the picked makers barely trade in them.** Combos only, single-sport, requester buys YES,
settled. Reproduce: `python -m src.ingest.nba_espn && python -m src.research.break_copy.run`.

## Data and windows
- Combos: on-chain RFQ fills through 2026-11-10 (NFL weeks 1-9; NBA 2026-10-20 to 11-10).
- NFL windows from nflverse snap times: quarter break = last snap of Q1 (Q3) + 40 s to first snap of
  Q2 (Q4) - 20 s; two-minute warning = last snap with > 2:00 on the clock + 40 s to the next snap - 20 s;
  halftime as before. Medians: quarter breaks and two-minute warnings 2.3-2.5 min, halftime 13 min
  (135-136 games each).
- NBA: ESPN play-by-play with wall-clock times (sportsdataverse release, 170 games, all matched to
  Polymarket slugs). End-of-period row to next period's first play; timeouts to the next play.
  Medians: quarter breaks 2.5 min, timeouts 2.9 min (1,626), halftime 15 min.
- A combo counts for a window when none of its legs is live and at least one leg is in that window.

## How much trading happens in stoppages (requests, whole sample)
| | Pregame | Live leg(s) | Halftime | Q1 break | Q3 break | 2-min warning H1 / H2 | Timeouts |
|---|---|---|---|---|---|---|---|
| NFL | 15,752 | 3,953 | 97 | 35 | 16 | 8 / 12 | - |
| NBA | 18,875 | 6,667 | 169 | 38 | 16 | - | 399 |

## Copy results (assume fill at the maker's price, maker side, held to settlement)
Test period: NFL weeks 4-9 (makers picked on weeks 1-3), NBA weeks 3+ (picked on weeks 1-2).
| Window | Picked makers | Every maker | Requests (test) |
|---|---|---|---|
| NFL pregame (reference) | +2.1% (-3.5 .. +6.9) | -4.1% (-13.3 .. +3.9) | 9,813 |
| NFL halftime | -11% (-39 .. +22), 22 fills | -0.3% (-18 .. +25) | 81 |
| NFL Q1 break | 2 fills | -23% (-85 .. -9) | 11 |
| NFL Q3 break | 7 fills | +26% (+12 .. +31) | 12 |
| NFL two-minute warning, H1 | 5 fills | -69% (-98 .. +44) | 7 |
| NBA pregame (reference) | +4.4% (-4.1 .. +13.7) | +6.1% (+1.2 .. +11.0) | 9,654 |
| NBA timeouts | -14% (-25 .. +9), 39 fills | -14% (-55 .. +9) | 185 |
| NBA halftime | 9 fills | -53% (-84 .. +5) | 64 |
| NBA Q1 / Q3 break | 0 / 2 fills | +16% (+3 .. +36) / -50% | 18 / 8 |

- Samples are tiny: 7-185 test requests per window over 5-17 days. The two intervals that exclude
  zero (NFL Q3 break, NBA Q1 break) rest on 12 and 18 requests; with ~30 cells, some are expected
  by chance, and their neighbours (NFL Q1 break, NBA Q3 break) point the other way.
- The picked makers rarely quote in stoppages (0-66 fills per window), so "copy the top makers in
  stoppages" mostly has nothing to copy.
- Re-quote evidence: 0-13% of stoppage fills are followed by another filled request on the same combo
  within 15 minutes in the same window, so a copier would rarely get to quote the same combo again.
- NBA pregame: selection on two weeks does not beat every maker (+4.4% vs +6.1%); the NFL pregame
  result (picked beat others) is in docs/copy_and_halftime.md.

## Caveats
- Window edges are estimated from snap / play times (+/- tens of seconds).
- "Assume fill" is an upper bound; maker profit is held to settlement (directional risk, as week 9 showed).
- NBA season is three weeks old; the NBA test is one week.
