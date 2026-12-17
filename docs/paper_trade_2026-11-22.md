# Paper trade, NFL week 11 (2026-11-21 to 2026-11-24), scored 2026-11-24

Rules frozen before the watch window: `configs/paper/paper_2026-11-22_NFL_week11.json` (2026-11-21 17:14 UTC,
commit 615734a). Primary rule: our rule (`nfl|top 5|pregame|$100-500|any|any`, same five wallets, not re-picked),
real fills only, copied at the full size the next request allowed, as in `docs/frozen/README.md`.
Nothing was sent to Polymarket.

## Result: our rule made no trades

| | Week 10 paper (frozen) | Week 11 paper |
|---|---|---|
| Signals (top-5 maker, pregame, maker risk $100-500) | - | 34 |
| Signals with a later request on the same combo | - | 1 (its makers did not sell above our price) |
| Copied fills | 6 | **0** |
| Money at risk / P&L | $8,201 / +$2,220 (+27.1%) | $0 / $0 |

- 33 of the 34 signals never saw another tradable (pre-kickoff) request on the same combo, so there was nothing to
  copy under the real-fill rule. 33 of the 34 came from one wallet; 26 were single-game combos.
- Week 11 adds no evidence for or against the rule; it shows the rule can go a whole weekend without a trade.

## Watcher ordering bug (found while scoring)

`paper_watch.py` handled the requests of each polling batch in transaction-hash order instead of block order, so a
request could be matched as the "later" request of a signal that came after it. Catch-up batches after a restart
span hours, so they were affected most. Fixed in the watcher (requests now handled in block order), and
`src/live/rebuild_fills.py` replays a week's `requests.jsonl` in block order to rebuild its paper fills.

- Week 11: our rule has 0 fills either way.
- Week 10 (frozen +27.1%): one of the 6 fills was matched to a request at 20:45:11 that came before its signal
  (20:46:49). In block order, the 20:45:11 request is itself a rule signal, copied by the 20:46:49 request (the
  same -$19 fill), and the 20:46:49 signal gets its own later request at 20:49:13, a further -$117 fill.
  Result in block order: **7 fills, $8,318 at risk, +$2,103, +25.3%** (vs +27.1% as frozen).
  `docs/frozen/` is unchanged pending a decision.
- The flat-$50 baseline books of both weeks are also affected (week 10: 58 filled paper fills had a
  later request that was not later); not re-scored here.

## Process
- Watch window 2026-11-21 17:14 - 2026-11-24 05:30 UTC. Each watcher run stopped at the 2-hour background limit
  and was restarted at check-ins; each restart read every missed block, so all 1,720 NFL requests were logged.
  Down 19:14 Sat - 12:01 Sun, 14:01-17:30 Sun, 19:30-20:45 Sun, 22:46 Sun - 00:50 Mon, 02:50 Mon - 00:45 Tue,
  and from 02:45 Tue. No errors.
- Leg results: fresh Polymarket token lookup (`data/raw/polymarket/tokens/settle_20261124T*.jsonl.gz`); all week-10
  rule legs resolved.
- Per-fill tables: `data/live/paper_2026-11-22_NFL_week11/primary_rule_fills.csv` (weeks 10 and 11, as logged and
  in block order).

## How makers did (weeks 10 and 11, from the watcher's request logs)

Every maker fill on an NFL combo request the watcher logged, combos whose games are all in that week, settled from a
fresh token lookup (all settled). Maker sells YES at P: P&L = shares x (P - YES), at risk = shares x (1 - P);
requester return = requester P&L / requester cost (shares x P). Coverage starts when each watch window opened
(week 11: Sat 17:14 UTC, so Thursday's IND@HOU and earlier requests are not included).

| | Week 10 | Week 11 |
|---|---|---|
| Maker fills / makers / combos | 3,882 / 106 / 1,132 | 3,005 / 103 / 1,096 |
| Maker money at risk | $1.00M | $1.26M |
| Maker P&L | -$328K (-32.8%) | -$106K (-8.4%) |
| Requester return on cost | +79.6% | +23.1% |
| Pregame makers | -28.3% | -14.9% |
| In-game (live) makers | -46.0% | +12.8% |
| Makers with $500+ at risk who made money | 10 of 55 | 15 of 51 |

- Makers lost again, but much less. Pregame they lost -14.9%; in-game they made +12.8% (week 10: -46%).
- The losses were concentrated: four favourites (KC, BUF, CHI, DAL) all won, and the 4-leg combos on those games cost
  makers about -$108K on their own (one combo -$36K across 81 fills).
- Top-5 makers (our rule's wallets): -27% pregame on $56K at risk (week 10: -13%). Makers 6-15: -7% on $169K.
- By price: makers did fine below 30c (+2% and +5%) and lost on 30c+ combos that came in. 8+ leg combos: +2% (2 of
  312 fills hit).
