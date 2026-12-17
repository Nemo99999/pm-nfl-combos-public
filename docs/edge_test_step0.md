# Edge test, Step 0: market-data inventory and mode decision (2026-10-29)

Question: do our calibrated models beat Polymarket prices on moneyline, total and player-prop
markets, net of fees and spread? Reproduce: `python -m src.ingest.nfl_markets`,
`python -m src.ingest.mirror_books --until 2026-10-29T00:00:00`, `python -m src.eval.market_inventory`
(tables in `reports/market_inventory/`). Config: `configs/edge_test.yaml`.

## Source
- **pmxt archive** (named in the brief): ends 2026-08-10T00, so it holds **no** 2026 regular-season
  game. Not usable.
- **PendulumFlow v3** (archive.pendulumflow.com, CC BY-NC 4.0): full Polymarket CLOB feed (book
  snapshots, price changes, best bid/ask, trades, resolutions), hourly files, no missing hour
  2026-09-03 .. 10-28. We downloaded the 242 hours around pregame decision times for weeks 1-7
  (sha256-verified, cut to pregame NFL rows: 603M rows, 9.4 GB).
- **Checks against independent sources:**
  1. 60/60 sampled trades exist on Polygon with the same token, price and size.
  2. Polymarket's own price history equals the mirror's mid (93-98% within 0.5 cent).
  3. Our own live `/books` snapshots of CAR@GB (2026-10-29 16:14 and 16:33 UTC) vs the mirror's
     book rebuilt at the same instant: best bid/ask identical for 1,538 of 1,538 tokens, full depth
     identical for 99.6%. (894 thin tokens had no full snapshot inside that hour, so could not be
     rebuilt from it.)
- From week 8 we also record books ourselves (GitHub Actions, branch `raw-books`).

## Game-level markets (2026 weeks 1-7: 107 games, all settled)
| Market | Games | Markets | Spread at kickoff -1 h (median) | Ask depth at -1 h (median) | Book updates |
|---|---|---|---|---|---|
| Moneyline | 107 | 107 | 1 cent | $1.2M (p10 $0.71M) | full snapshot every ~8 s |
| Totals (alternate lines) | 107 | 3,438 | 2 cents | $12.8k (p10 $2.1k) | ~40-75 s |
| Spreads (alternate lines) | 107 | 3,623 | 1-3 cents | | ~40-75 s |
Every game has a usable book (both sides, spread <= 10 cents) at -24 h, -6 h, -1 h and -15 min.
Settlement is in the data (`market_resolved`) and in Gamma (`outcomePrices`). In-play rows were
not downloaded (pregame study).

## Player props
2,824 player-games listed (601 players); 25,895 markets, all resolved. Numeric line and player
name in every title. Books, not just trades. Most props are thin; usable at kickoff -1 h
(spread <= 10 cents, settled):

| Stat | Player-games | Median spread | Median ask depth | Share with >= $100 |
|---|---|---|---|---|
| Anytime TD | 1,482 | 4 c | $4,170 | 86% |
| 2+ TDs | 887 | 1.8 c | $78 | 49% |
| Receptions | 426 | 6 c | $232 | 76% |
| Receiving yards | 291 | 6 c | $131 | 72% |
| Rushing yards | 158 | 5 c | $256 | 81% |
| Passing TDs | 129 | 6 c | $655 | 72% |
| Passing yards | 109 | 7 c | $122 | 70% |
| Completions / attempts | 24 / 16 | 4.5 / 8 c | $1,724 / $204 | |

Void rule (Polymarket market text): an inactive player's Over/Yes **loses**; nothing is voided.
Stat corrections after the game do not count; overtime counts.

## Mode decision (thresholds in `configs/edge_test.yaml`)
- **Game-level comparison: ON** - 107 games with a usable moneyline book (and 107 with totals)
  at kickoff -1 h; threshold ~100. Small sample: 107 games is the whole test set.
- **Props: MODE A** - 1,920 player-games with a usable, settled prop book at kickoff -1 h;
  threshold ~100. Results will be split by stat and liquidity bucket because most of the count
  comes from anytime-TD markets and many books hold under $100.

## Facts that affect Step 3-4
- **Fees** (per market, fixed at listing, verified on-chain): 0.05 x p(1-p) per share in week 1,
  0 in most week 2-3 markets, 0.03 from week 4. Makers pay nothing.
- Prop prices from Polymarket's price history are mids of wide books; the order book is what is
  executable.
- Test period: 2026 weeks 1-7 only (models trained on 2016-2025). 107 games is a small sample;
  confidence intervals will be clustered by game.
