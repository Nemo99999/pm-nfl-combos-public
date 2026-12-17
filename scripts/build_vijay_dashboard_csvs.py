"""Dashboard data for Vijay's NFL $500+ maker-copy strategy (Copy Scenario Explorer, "Vijay's strategy").

Reproduced here (run his code, unchanged, from a checkout of his branch):
  vijay_book_weekly.csv   his $1,000 book under the deployed rules (deploy_strategy.run_backtest(load_tape()),
                          configs/live/nfl_mm_500.json), one row per ISO week, plus a summary row (week = "total")
  vijay_pool_weekly.csv   his unlimited pool: each $500+ signal's first winnable later request at full size
                          (combined_equity._nfl_opps(500)), per NFL week
Copied from his handoff (2026-11-16 7:55 PM ET), not rerun: pmus_week_replay.py and data/snapshots/2026-11-16/
are not pushed:
  vijay_reported.csv      Polymarket US week-10 dry-run replay variants, and his post-rebuild international figures
Run: PYTHONPATH=<checkout of origin/cursor/pmus-rate-limit-handling-c167> python scripts/build_vijay_dashboard_csvs.py
     (the checkout needs data/ pointing at this repo's data/)
"""
from pathlib import Path

import polars as pl
from src.research.pregame_copy.combined_equity import _nfl_opps          # Vijay's branch
from src.research.pregame_copy.deploy_strategy import load_tape, run_backtest

OUT = Path(__file__).resolve().parents[1] / "docs" / "dashboards" / "data"

r = run_backtest(load_tape())
wk = pl.DataFrame(r["weekly"]).with_columns(pl.col("week").alias("id"))
tot = pl.DataFrame([{"id": "total", "week": "total", "signals": r["signals"], "taken": r["taken"], "deployed": wk["deployed"].sum(),
                     "pnl": r["total_pnl"], "wins": wk["wins"].sum(), "losses": wk["losses"].sum(), "bankroll": r["final_bankroll"],
                     "sized_roi": r["total_pnl"] / wk["deployed"].sum(), "max_drawdown": r["max_drawdown"], "worst_week": r["worst_week"]}])
pl.concat([wk.with_columns(pl.lit(None, pl.Float64).alias("max_drawdown"), pl.lit(None, pl.Float64).alias("worst_week")), tot], how="diagonal_relaxed") \
  .select("id", "week", "signals", "taken", "deployed", "pnl", "wins", "losses", "bankroll", "sized_roi", "max_drawdown", "worst_week") \
  .write_csv(OUT / "vijay_book_weekly.csv")

d = _nfl_opps(500)
pool = (d.group_by("week").agg(pl.len().alias("fills"), pl.col("capital").sum().round(2).alias("posted"), pl.col("pnl").sum().round(2).alias("pnl"),
                               (pl.col("pnl") > 0).sum().alias("wins"), (pl.col("pnl") < 0).sum().alias("losses")).sort("week"))
pool = pl.concat([pool.with_columns(pl.col("week").cast(pl.Utf8)),
                  pool.select(pl.lit("total").alias("week"), pl.col("fills").sum(), pl.col("posted").sum(), pl.col("pnl").sum(), pl.col("wins").sum(), pl.col("losses").sum())])
pool.with_columns(pl.col("week").alias("id"), (pl.col("pnl") / pl.col("posted")).alias("roi")).select("id", "week", "fills", "posted", "pnl", "roi", "wins", "losses") \
    .write_csv(OUT / "vijay_pool_weekly.csv")

# Handoff tables, typed exactly as given
rep = [
    ("pmus|whole", "Polymarket US week 10 (dry-run replay)", "Deployed rules (whole RFQ only)", 28, 498.36, 3.21, 0.0064, "28/0", 0.0055, "10 open, $115.17"),
    ("pmus|partial", "Polymarket US week 10 (dry-run replay)", "What-if: partial fills", 14, 495.94, 1.97, 0.0040, "14/0", 0.0040, "0"),
    ("pmus|sunday_whole", "Polymarket US week 10 (dry-run replay)", "Sunday games only, whole", 30, 499.61, 5.00, 0.0100, "30/0", 0.0119, "0"),
    ("pmus|sunday_partial", "Polymarket US week 10 (dry-run replay)", "Sunday games only, partial", 17, 500.00, 4.85, 0.0097, "17/0", 0.0100, "0"),
    ("pmus|pool_eligible_fills", "Polymarket US week 10 (dry-run replay)", "Pool: eligible fills, no bankroll", 1572, 1463757, 28400, 0.0194, "1572/0", 0.0124, "533 open, $316,655"),
    ("pmus|pool_source_signals", "Polymarket US week 10 (dry-run replay)", "Pool: the $500+ maker prints", 1195, 2079075, 32808, 0.0158, "1195/0", 0.0056, "250 open"),
    ("intl|w1-9", "International, after his 7:52 PM rebuild", "Pool, weeks 1-9", 126, 211814, 26098, 26098 / 211814, "113/13", None, ""),
    ("intl|w1-10", "International, after his 7:52 PM rebuild", "Pool, weeks 1-10", 130, 215275, 22879, 22879 / 215275, "114/16", None, ""),
    ("intl|book", "International, after his 7:52 PM rebuild", "$1,000 book, deployed rules: $1,393.23 final, 109 of 130 taken, max drop 17.6%", 109, None, 393.23, None, "", None, ""),
]
pl.DataFrame(rep, schema=["id", "test", "variant", "settled", "posted", "pnl", "roi", "won_lost", "median_p", "open"], orient="row").write_csv(OUT / "vijay_reported.csv")
print("wrote vijay_*.csv")
