"""Build the extra Copy Scenario Explorer data files (docs/dashboards/data/):
  copy_filters.csv  one filter at a time, picked on NFL weeks 1-3, checked on weeks 4-9
                    (reports/scenarios/filters_nfl_w13_w49.csv, from src.research.scenarios.filters)
  big_trades.csv    copy every $500+ / $1,000+ maker trade, sizing rules on $10,000 (docs/tables/big_trades[_500]_summary.csv)
  risk_limits.csv   risk limits (one per combo, per-game cap, loss stop) on NFL weeks 4-9 and the week-10 paper trade
                    (docs/tables/risk_limits.csv, from src.research.scenarios.risk_limits)
  paper_books.csv   live paper trades per book (data/live/<name>/scored_books.csv from src.live.score_paper,
                    plus signal counts from signals.jsonl)
Run: python scripts/build_dashboard_extra_csvs.py
"""
import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "dashboards" / "data"
NAMES = {"size": "Maker's stake", "price": "YES price", "legs": "Legs", "markup": "Price vs fair value", "hours": "Hours to last kickoff",
         "delay": "Wait for the later request", "makers": "Makers on the request", "maker_n": "Maker's settled bets", "maker_roi": "Maker's ROI so far",
         "requester": "Requester's record", "same_game": "Same game?", "props": "Player props?", "top15": "Wallet", "window": "When placed", "all": "All"}

f = pl.read_csv(ROOT / "reports" / "scenarios" / "filters_nfl_w13_w49.csv")
f = f.with_columns(pl.col("filter").replace_strict(NAMES, default=pl.col("filter")).alias("filter_name"),
                   (pl.col("filter") + "|" + pl.col("value")).alias("id"))
f.select("id", "filter", "filter_name", "value", "pick_n", "pick_ret", "pick_lo", "pick_hi", "test_n", "test_ret", "test_lo", "test_hi").write_csv(OUT / "copy_filters.csv")

b = pl.concat([pl.read_csv(ROOT / "docs" / "tables" / f).with_columns(pl.lit(m).alias("min_risk"))
               for m, f in [(500, "big_trades_500_summary.csv"), (1000, "big_trades_summary.csv")]])
b = b.with_columns((pl.col("min_risk").cast(pl.Utf8) + "|" + pl.col("sport") + "|" + pl.col("rule")).alias("id"))
b.select("id", "min_risk", "sport", "rule", "final", "return", "max_drawdown", "copies", "staked", "win_rate").write_csv(OUT / "big_trades.csv")

TRADES = [("paper_2026-11-12_WAS_NYG", "Thu Nov 12: WAS@NYG", "$10 risked per fill, $1,000 bankroll"),
          ("paper_2026-11-15_NFL_week10", "Week 10 weekend (Nov 14-16)", "$50 risked per fill, $10,000 bankroll")]
rows = []
for name, label, stake in TRADES:
    d = ROOT / "data" / "live" / name
    cfg = json.loads((ROOT / "configs" / "paper" / f"{name}.json").read_text())
    books = list(dict.fromkeys(["top2", "top15", *cfg.get("rule_books", {}), "every_maker"]))
    sig = [json.loads(l) for l in open(d / "signals.jsonl")]
    sb = pl.read_csv(d / "scored_books.csv").filter(pl.col("window") == "all")
    for capped in (True, False):
        for bk in books:
            n_sig = sum(1 for s in sig if bk == "every_maker" or bk in s["books"])
            r = sb.filter(pl.col("book") == bk, pl.col("weekly_cap") == capped)
            base = {"id": f"{name}|{bk}|{'cap' if capped else 'nocap'}", "trade": label, "stake_rule": stake, "book": bk,
                    "weekly_cap": capped, "signals": n_sig}
            if r.height:
                rows.append(base | r.drop("book", "weekly_cap", "window").to_dicts()[0])
            else:
                rows.append(base | {"paper_fills": 0, "settled": 0, "open": 0, "staked_settled": 0.0, "pnl": 0.0, "ret_per_risk": None, "won": 0, "staked_open": 0.0})
pl.DataFrame(rows, infer_schema_length=None).write_csv(OUT / "paper_books.csv")
pl.read_csv(ROOT / "docs" / "tables" / "risk_limits.csv").write_csv(OUT / "risk_limits.csv")
print("wrote", [p.name for p in OUT.glob("*.csv")])
