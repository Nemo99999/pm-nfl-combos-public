# Frozen results (2026-11-19)

These are the final numbers for the report and presentation. Later data downloads, rebuilds or re-runs
do not change them. Code and data state: commit 5f6334e (main), tag `results-frozen-2026-11-19`.

Rule: leaderboard_sized id `nfl|top 5|pregame|$100-500|any|any` (confidential; "our rule" in the deck).
Sizing: copy at the full size the next request allowed (real fills only: the first later request on the
same combo, the shares of its makers who sold YES above our price P, capped at that request's size).
P&L = won shares x (P - YES settlement); money at risk = won shares x (1 - P). Maker fee 0.

| Period | Fills | At risk | P&L | Return |
|---|---|---|---|---|
| Weeks 1-3 (selection) | 96 | $51,487 | +$35,134 | +68.2% |
| Weeks 4-9 (backtest test) | 58 | $23,504 | +$10,583 | **+45.0%** |
| Week 10 (live paper trade, Nov 15-16) | 6 | $8,201 | +$2,220 | **+27.1%** |

Weekly detail: `strategy_weekly.csv` (from `python -m src.research.scenarios.strategy_weekly`).
Leaderboard row with CIs: `rule_row.csv` (test-week 95% CI +10% to +106%).
Decisions recorded: the request-size sizing is kept as reported (not re-capped at the maker's size), and the
Nov 11-16 holdout re-scoring is not used; week 10 is the live paper trade.

## Note added 2026-11-24: correct method for simulation and live use

The week-10 +27.1% stays as the reported number for the report and presentation (user's decision, 2026-11-24).
It was scored from the watcher's paper fills, which handled each polling batch's requests in transaction-hash
order rather than block order (bug found 2026-11-24, see `docs/paper_trade_2026-11-22.md`). For any actual
simulation or live use, process requests in block order: `paper_watch.py` now does, and
`python -m src.live.rebuild_fills configs/paper/<name>.json` rebuilds a past week from its request log. Week 10
in block order: 7 fills, $8,318 at risk, +$2,103, **+25.3%**. Weeks 1-9 come from the chain-data backtest
(`src/research/scenarios`), which orders requests by time, and are not affected.
