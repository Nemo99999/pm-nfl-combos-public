# Dashboards (claude.ai artifacts)

The Copy Scenario Explorer shows the copy-trading results (real fills only). They live on claude.ai (private until shared from
each page's Share menu); the page source and the exact data files they read are kept here.

| Dashboard | Page source | Data files | Made by |
|---|---|---|---|
| Copy-Trading Results (retired 2026-11-13; copies at the copied wallet's own price, an upper bound) | `retired/copy_trading_results.html` | `data/copy_summary.csv`, `maker_follow_weekly.csv`, `break_inventory.csv`, `break_results.csv` | `scripts/build_copy_results_csvs.py` (after `src.research.break_copy.run`) |
| Copy Scenario Explorer: every scenario (sport x wallets x fill rule x timing x trade size), cumulative paths, heatmaps, bankroll, persistence, fill rates, leaderboard | `copy_scenario_explorer.html` | `data/summary.csv`, `weekly.csv`, `bankroll.csv`, `picked.csv` (real fills only); since 2026-11-17 also `copy_filters.csv`, `big_trades.csv`, `paper_books.csv` | `python -m src.research.scenarios.run` (writes reports/scenarios/), then keep `fill == secondary`; the three newer files: `python scripts/build_dashboard_extra_csvs.py` |

The pages are written for the claude.ai dashboard type (they call `dash.data`, `dash.draw`), so
they do not open as plain HTML files; the CSVs open anywhere. Backtest data through 2026-11-10; paper trades through 2026-11-16.

Vijay's strategy section (since 2026-11-17): `data/vijay_book_weekly.csv` and `data/vijay_pool_weekly.csv` come from his code, unchanged, on
`origin/cursor/pmus-rate-limit-handling-c167` (`scripts/build_vijay_dashboard_csvs.py`, run with that checkout on PYTHONPATH);
`data/vijay_reported.csv` is typed from his 2026-11-16 handoff (Polymarket US week-10 replay and post-rebuild figures), not rerun.
