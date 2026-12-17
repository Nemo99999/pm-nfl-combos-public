"""Assemble the dashboard's CSVs from the computed results (no new analysis)."""
import re, polars as pl, numpy as np
from pathlib import Path
import src.research.pregame_copy.assume_fill as A
OUT = Path("/tmp/claude-0/-home-user/1ff3d741-8d05-5890-853c-509fe32123e7/scratchpad/dash")
rows = []
def add(family, strategy, period, n, roi, lo, hi, unit):
    rows.append(dict(family=family, strategy=strategy, period=period, n=int(n), roi=round(roi, 4),
                     roi_lo=None if lo is None or lo != lo else round(lo, 4), roi_hi=None if hi is None or hi != hi else round(hi, 4), unit=unit))
# combos (scripts/copy_trading_test.py, weeks 1-5 select, 6-9 score)
log = Path("/home/user/logs/copy_combo.log").read_text()
for pat, name in ((r"copy top 10 by ROI\s+:\s+(\d+) trades.*ROI ([+-][\d.]+)% \(95% CI ([+-][\d.]+)% \.\. ([+-][\d.]+)%", "Combo requesters, top 10 by ROI"),
                  (r"copy all qualifying wallets\s+:\s+(\d+) trades.*ROI ([+-][\d.]+)% \(95% CI ([+-][\d.]+)% \.\. ([+-][\d.]+)%", "Combo requesters, all qualifying"),
                  (r"copy top 10 makers by \$ P&L: (\d+) fills, ROI ([+-][\d.]+)% \(95% CI ([+-][\d.]+)% \.\. ([+-][\d.]+)%", "Combo makers, top 10 by P&L"),
                  (r"all makers: (\d+) fills, ROI ([+-][\d.]+)% \(95% CI ([+-][\d.]+)% \.\. ([+-][\d.]+)%", "Combo makers, every maker")):
    m = re.search(pat, log); n, r, lo, hi = m.groups()
    add("Combos, all game times", name, "weeks 6-9", n, float(r)/100, float(lo)/100, float(hi)/100, "copies")
# single markets pregame
s = pl.read_csv("/home/user/reports/copy_trading/copy_results.csv").filter(pl.col("signal") == "all bets", pl.col("slippage") == 0)
for g, name in (("top 25 by P&L", "Single markets, top 25 by P&L"), ("top 100 by P&L", "Single markets, top 100 by P&L"), ("every wallet", "Single markets, every wallet")):
    x = s.filter(pl.col("group") == g).row(0, named=True)
    add("Single markets, pregame", name, "weeks 6-9", x["copies"], x["roi"], x["roi_lo"], x["roi_hi"], "copies")
# halftime single markets
h = pl.read_csv("/home/user/reports/halftime/copy_results.csv").filter(pl.col("slippage") == 0)
for who, g, name in (("makers", "top 10 by P&L", "Halftime makers, top 10"), ("makers", "every wallet", "Halftime makers, every maker"), ("all fills", "every wallet", "Halftime, every wallet")):
    x = h.filter(pl.col("who") == who, pl.col("group") == g).row(0, named=True)
    add("Single markets, halftime", name, "weeks 6-9", x["copies"], x["roi"], x["roi_lo"], x["roi_hi"], "copies")
# Vijay's pregame maker-follow (his code, data through week 9)
A.ALL_WEEKS = list(range(1, 10)); req, fills = A._idle_universe()
picked = A._successful_makers(A._wallet_stats(fills, req, [1, 2, 3])); allm = fills["maker"].unique().to_list()
others = [m for m in allm if m not in picked]
def boot(d):
    g = d.with_columns(pl.col("signal_time").dt.date().alias("day")).group_by("day").agg(pl.col("pnl").sum(), pl.col("capital").sum())
    n_, c = g["pnl"].to_numpy(), g["capital"].to_numpy(); idx = np.random.default_rng(0).integers(0, len(n_), (2000, len(n_)))
    r = n_[idx].sum(1) / c[idx].sum(1); return n_.sum() / c.sum(), np.percentile(r, 2.5), np.percentile(r, 97.5)
sp, so = A._assume_fill_signals(fills, req, picked), A._assume_fill_signals(fills, req, others)
for lab, wk in (("weeks 4-8", [4, 5, 6, 7, 8]), ("week 9", [9]), ("weeks 4-9", [4, 5, 6, 7, 8, 9])):
    for name, s_ in (("Pregame maker-follow, 15 picked makers", sp), ("Pregame maker-follow, other makers", so)):
        d = s_.filter(pl.col("week").is_in(wk)); r, lo, hi = boot(d)
        add("Combos, pregame maker-follow (Vijay)", name, lab, d.height, r, lo, hi, "fills")
weekly = (sp.group_by("week").agg((pl.col("pnl").sum() / pl.col("capital").sum()).alias("picked_roi"), pl.len().alias("picked_fills"))
          .join(so.group_by("week").agg((pl.col("pnl").sum() / pl.col("capital").sum()).alias("other_roi"), pl.len().alias("other_fills")), on="week")
          .sort("week").with_columns(pl.when(pl.col("week") <= 3).then(pl.lit("selection")).otherwise(pl.lit("test")).alias("period"),
                                     pl.col("picked_roi", "other_roi").round(4)))
weekly.write_csv(OUT / "maker_follow_weekly.csv")
pl.DataFrame(rows).write_csv(OUT / "copy_summary.csv")
inv = pl.read_csv("/home/user/reports/break_copy/inventory.csv").select("sport", pl.col("label").alias("window"), "rfqs", "rfqs_test", "maker_fills", "picked_fills")
inv.write_csv(OUT / "break_inventory.csv")
res = pl.read_csv("/home/user/reports/break_copy/results.csv").with_columns(pl.col("roi", "roi_lo", "roi_hi", "requoted_share").round(4), pl.col("pnl").round(0))
res.write_csv(OUT / "break_results.csv")
print(pl.read_csv(OUT / "copy_summary.csv")); print(weekly)
