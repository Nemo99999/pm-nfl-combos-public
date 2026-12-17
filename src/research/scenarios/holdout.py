"""Score the rules frozen in configs/holdout/holdout_2026-11-11_16.json (commit ae75d14, before that
week's chain data was downloaded) on the holdout days, and on the earlier weeks for comparison.

Copies: real (secondary) fills of maker fills placed pregame, single-sport combos, settled only
(src/research/scenarios/filters.features). Equal stake: return = mean (P - settle) / (1 - P);
95% interval resamples game days. Also the return weighted by money at risk, for comparison.
Earlier period: NFL weeks 4-9 (after the top-15 picking weeks), NBA before 2026-11-11.
Outputs: reports/scenarios/holdout.csv
Run: python -m src.research.scenarios.holdout
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import polars as pl

from src.paths import ROOT
from src.research.scenarios.filters import _stat, features

CFG = json.loads((ROOT / "configs" / "holdout" / "holdout_2026-11-11_16.json").read_text())
D0, D1 = (date.fromisoformat(x) for x in CFG["holdout_days_utc"])
OUT = ROOT / "reports" / "scenarios"


def run() -> None:
    picked = pl.read_csv(OUT / "picked.csv").filter(pl.col("sport") == "nfl").sort("rank")["maker"].to_list()
    rules = {
        "A_nfl_top15": ("nfl", pl.col("maker").is_in(picked)),
        "B_nfl_longshot": ("nfl", pl.col("maker_yes") < 0.10),
        "C_nfl_8legs": ("nfl", pl.col("n_legs") >= 8),
        "D_nfl_500plus": ("nfl", pl.col("risk") >= 500),
        "E_nba_every": ("nba", pl.lit(True)),
        "baseline_nfl_every": ("nfl", pl.lit(True)),
        # addendum (configs/holdout/... "addendum", added before the holdout data was processed)
        "F_nfl_top5_100_500": ("nfl", pl.col("maker").is_in(picked[:5]) & pl.col("risk").is_between(100, 500, closed="left")),
        "G_nfl_top5_30_60c": ("nfl", pl.col("maker").is_in(picked[:5]) & pl.col("maker_yes").is_between(0.30, 0.60, closed="left")),
        "H_nba_every_10_30c": ("nba", pl.col("maker_yes").is_between(0.10, 0.30, closed="left")),
    }
    data = {s: features(s).filter(pl.col("label") == "pregame") for s in ("nfl", "nba")}
    rng = np.random.default_rng(20261117)
    rows = []
    for rule, (sport, cond) in rules.items():
        d = data[sport].filter(cond)
        hold = d.filter(pl.col("day").is_between(D0, D1))
        before = d.filter(pl.col("week").is_between(4, 9)) if sport == "nfl" else d.filter(pl.col("day") < D0)
        for period, x in [("holdout", hold), ("before", before)]:
            st = _stat(x, rng)
            rows.append({"id": f"{rule}|{period}", "rule": rule, "sport": sport, "period": period, "copies": st["copies"],
                         "combos": x["combo_condition_id"].n_unique(), "days": st["days"], "ret": st["ret"], "lo": st["lo"], "hi": st["hi"],
                         "won": float((x["ret_per_risk"] > 0).mean()) if x.height else None,
                         "weighted": float(x["pnl_sec"].sum() / x["sec_risk"].sum()) if x.height else None,
                         "passes": bool(st["ret"] is not None and st["lo"] is not None and st["ret"] > 0 and st["lo"] > 0)})
    out = pl.DataFrame(rows)
    out.write_csv(OUT / "holdout.csv")
    pl.Config.set_tbl_rows(20); pl.Config.set_tbl_width_chars(200)
    print(out.drop("id").with_columns(pl.col("ret", "lo", "hi", "won", "weighted").round(3)))
    print("holdout data covers", data["nfl"]["day"].max(), "(NFL)", data["nba"]["day"].max(), "(NBA)")


if __name__ == "__main__":
    run()
