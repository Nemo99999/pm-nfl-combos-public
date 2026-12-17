"""Weekly results of one copy rule at the maker's size: NFL pregame, top 5 makers picked on weeks 1-3,
maker stake $100-500 (leaderboard_sized id nfl|top 5|pregame|$100-500|any|any), real fills only.
Backtest weeks from the chain data; week 10 from the live paper trade (data/live/paper_2026-11-15_NFL_week10),
scored at the maker's size: won shares x (P - YES settlement), money at risk won shares x (1 - P).
Outputs: reports/scenarios/strategy_weekly_top5_100_500.csv
Run: python -m src.research.scenarios.strategy_weekly
"""
from __future__ import annotations

import json

import polars as pl

from src.paths import ROOT
from src.research.scenarios.run import _signals, _universe

OUT = ROOT / "reports" / "scenarios"
PAPER = ROOT / "data" / "live" / "paper_2026-11-15_NFL_week10"


def run() -> None:
    picked = pl.read_csv(OUT / "picked.csv").filter(pl.col("sport") == "nfl").sort("rank")["maker"].to_list()[:5]
    req, fills = _universe("nfl")
    c = _signals(req, fills).filter(pl.col("label") == "pregame", pl.col("maker").is_in(picked),
                                    pl.col("risk").is_between(100, 500, closed="left"), pl.col("sec_shares") > 0)
    wk = (c.group_by("week").agg(pl.len().alias("fills"), pl.col("combo_condition_id").n_unique().alias("combos"),
                                 pl.col("sec_risk").sum().alias("risked"), pl.col("pnl_sec").sum().alias("pnl"),
                                 (pl.col("pnl_sec") > 0).sum().alias("won"), pl.col("pnl_sec").max().alias("best_fill"))
          .sort("week").with_columns(pl.when(pl.col("week") <= 3).then(pl.lit("selection weeks")).otherwise(pl.lit("test weeks")).alias("period")))
    # week 10 from the paper trade
    pf = pl.DataFrame([json.loads(l) for l in open(PAPER / "paper_fills.jsonl")]).filter(pl.col("filled"))
    pf = pf.filter(pl.col("maker").is_in(picked), (pl.col("shares") * (1 - pl.col("P"))).is_between(100, 500, closed="left"))
    sc = (pl.read_csv(PAPER / "scored_fills.csv").filter(~pl.col("capped"), pl.col("book") == "every_maker")
          .select("time", "combo", "maker", "P", "yes").unique())
    x = pf.join(sc, on=["time", "combo", "maker", "P"], how="left").filter(pl.col("yes").is_not_null()).with_columns(
        (pl.col("won_shares") * (pl.col("P") - pl.col("yes"))).alias("pnl"))
    w10 = pl.DataFrame([{"week": 10, "fills": x.height, "combos": x["combo"].n_unique(), "risked": float(x["risk"].sum()),
                         "pnl": float(x["pnl"].sum()), "won": int((x["pnl"] > 0).sum()), "best_fill": float(x["pnl"].max()),
                         "period": "week 10 paper trade"}])
    out = pl.concat([wk, w10], how="diagonal_relaxed").with_columns(
        (pl.col("pnl") / pl.col("risked")).alias("ret"), pl.col("week").cast(pl.Utf8).alias("id"),
        pl.col("risked").round(2), pl.col("pnl").round(2), pl.col("best_fill").round(2))
    out.select("id", "week", "period", "fills", "combos", "risked", "pnl", "ret", "won", "best_fill").write_csv(OUT / "strategy_weekly_top5_100_500.csv")
    print(out)


if __name__ == "__main__":
    run()
