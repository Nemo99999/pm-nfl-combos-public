"""Every copy strategy we can define, ranked the honest way: equal stake per copy, real fills only.

Grid: sport x wallet group (top 2/5/15 picked on the selection weeks, rolling top 5, other makers,
every maker) x timing (pregame, halftime, pregame + all stoppages) x at most one filter: maker's
stake, YES price or number of legs (or none). Each scenario is scored on its selection weeks and its
test weeks (NFL 1-3 / 4-9, NBA 1-2 / 3+, as src/research/scenarios/run.py).
Per period: copies, distinct combos, game days, equal-stake return = mean (P - settle)/(1 - P) with a
95% interval resampling game days, the size-weighted return (what the dashboard's charts show), the
share of copies on the single busiest combo, and the share of test weeks with a positive return.
"Clears zero" = the test-week interval is above zero. With ~460 scenarios, about 5% would clear zero
by luck if nothing worked, so the count is compared with that.
Outputs: reports/scenarios/leaderboard.csv
Run: python -m src.research.scenarios.leaderboard
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.paths import ROOT
from src.research.break_copy.run import SPLITS
from src.research.scenarios.filters import _stat
from src.research.scenarios.run import _groups, _signals, _universe

OUT = ROOT / "reports" / "scenarios"
TIMINGS = {"pregame": ["pregame"], "halftime": ["halftime"],
           "pregame + stoppages": ["pregame", "halftime", "q1_break", "q3_break", "two_min_h1", "two_min_h2", "timeout", "multi"]}
FILTERS = {"none": [("all", pl.lit(True))],
           "maker stake": [("<$100", pl.col("risk") < 100), ("$100-500", pl.col("risk").is_between(100, 500, closed="left")),
                           ("$500-1k", pl.col("risk").is_between(500, 1000, closed="left")), ("$1k+", pl.col("risk") >= 1000)],
           "YES price": [("<10c", pl.col("maker_yes") < 0.10), ("10-30c", pl.col("maker_yes").is_between(0.10, 0.30, closed="left")),
                         ("30-60c", pl.col("maker_yes").is_between(0.30, 0.60, closed="left")), ("60c+", pl.col("maker_yes") >= 0.60)],
           "legs": [("2", pl.col("n_legs") == 2), ("3-4", pl.col("n_legs").is_between(3, 4)), ("5-7", pl.col("n_legs").is_between(5, 7)),
                    ("8+", pl.col("n_legs") >= 8)]}
MIN_COPIES, MIN_COMBOS = 50, 30


def run() -> None:
    rng = np.random.default_rng(20261117)
    legs = pl.read_parquet(ROOT / "data" / "processed" / "combo_trades.parquet", columns=["tx_hash", "settlement_idx", "n_legs"])
    rows = []
    for sport in ("nfl", "nba"):
        train, test = SPLITS[sport]
        req, fills = _universe(sport)
        s = _signals(req, fills).join(legs, on=["tx_hash", "settlement_idx"], how="left")
        groups, _ = _groups(s, train, test)
        c = s.filter(pl.col("sec_shares") > 0)
        for gname, gexpr in groups.items():
            for tname, labels in TIMINGS.items():
                base = c.filter(gexpr, pl.col("label").is_in(labels))
                for fname, opts in FILTERS.items():
                    for val, fexpr in opts:
                        d = base.filter(fexpr)
                        row = {"id": f"{sport}|{gname}|{tname}|{fname}|{val}", "sport": sport, "wallets": gname, "timing": tname,
                               "filter": fname, "value": val}
                        for pname, weeks in (("sel", train), ("test", test)):
                            x = d.filter(pl.col("week").is_in(weeks))
                            st = _stat(x, rng)
                            wk = x.group_by("week").agg(pl.col("ret_per_risk").mean().alias("r"))
                            row |= {f"{pname}_copies": x.height, f"{pname}_combos": x["combo_condition_id"].n_unique() if x.height else 0,
                                    f"{pname}_days": st["days"], f"{pname}_ret": st["ret"], f"{pname}_lo": st["lo"], f"{pname}_hi": st["hi"],
                                    f"{pname}_weighted": float(x["pnl_sec"].sum() / x["sec_risk"].sum()) if x.height and x["sec_risk"].sum() > 0 else None,
                                    f"{pname}_top_combo_share": float(x["combo_condition_id"].value_counts()["count"].max() / x.height) if x.height else None,
                                    f"{pname}_weeks_up": f"{int((wk['r'] > 0).sum())}/{wk.height}" if x.height else "0/0"}
                        rows.append(row)
        print(sport, "done", flush=True)
    out = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        ((pl.col("test_copies") >= MIN_COPIES) & (pl.col("test_combos") >= MIN_COMBOS)).alias("enough"),
        (pl.col("test_lo") > 0).fill_null(False).alias("clears_zero"))
    out.write_csv(OUT / "leaderboard.csv")
    e = out.filter(pl.col("enough"))
    print(f"scenarios: {out.height}, with >= {MIN_COPIES} test copies on >= {MIN_COMBOS} combos: {e.height}; "
          f"test interval above zero: {e['clears_zero'].sum()} (about {0.025 * e.height:.0f} expected by luck, one-sided); "
          f"positive in both periods: {e.filter((pl.col('sel_ret') > 0) & (pl.col('test_ret') > 0)).height}")
    pl.Config.set_tbl_rows(30); pl.Config.set_tbl_width_chars(250); pl.Config.set_fmt_str_lengths(40)
    show = ["sport", "wallets", "timing", "filter", "value", "sel_copies", "sel_ret", "test_copies", "test_combos", "test_ret", "test_lo", "test_hi",
            "test_weighted", "test_top_combo_share", "test_weeks_up"]
    print(e.sort("test_ret", descending=True).select(show).head(25).with_columns(pl.col(pl.Float64).round(3)))


if __name__ == "__main__":
    run()
