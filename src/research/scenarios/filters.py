"""Which maker trades are worth copying? One filter at a time, chosen on discovery weeks, checked on
weeks the choice never saw.

Every copy is a real (secondary) fill on a pregame or halftime combo (src/research/scenarios/run.py),
sized flat: $100 at risk per copy, so a filter's return is the mean of (P - settle)/(1 - P) over
its copies. CIs resample game days.
  discovery  NFL weeks 1-5          (filters are read here)
  holdout    NFL weeks 6-9, NBA weeks 1-4 (never used to choose)
Features, all known when we would quote (history uses only bets settled before the signal: last
leg start + SETTLE_LAG):
  size        maker's money at risk on the signal
  price       the combo's YES price P the maker sold at
  legs        number of legs; same_game; props (NFL: any player-prop leg)
  markup      P / independence fair value (product of leg mids; NFL only)
  hours       hours from the signal to the last leg's start
  delay       time from the signal to the later request that fills us
  makers      makers sharing the signal's request
  maker_n     maker's earlier fills; maker_roi: maker's settled ROI so far
  top15       maker is in the top 15 picked on NFL weeks 1-3 (reports/scenarios/picked.csv)
  requester   requester's settled ROI so far (losing requester = ROI <= -20% on >= 5 bets)
  window      pregame or halftime
Outputs: reports/scenarios/filters.csv
Run: python -m src.research.scenarios.filters
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from src.paths import PROCESSED, ROOT
from src.research.scenarios.run import KEY, _signals, _universe

OUT = ROOT / "reports" / "scenarios"
SETTLE_LAG = timedelta(hours=4)
DISCOVERY = ("nfl", [1, 2, 3, 4, 5])
HOLDOUTS = [("nfl", [6, 7, 8, 9]), ("nba", [1, 2, 3, 4])]


def _settled_history(df: pl.DataFrame, who: str, pnl: str, risk: str, prefix: str) -> pl.DataFrame:
    """For each row, `who`'s cumulative pnl/risk/count over rows settled before this row's time."""
    s = (df.select(who, pl.col("settle_at").alias("t"), pl.col(pnl).alias("p"), pl.col(risk).alias("r"))
         .sort(who, "t").with_columns(pl.col("p").cum_sum().over(who).alias("cp"), pl.col("r").cum_sum().over(who).alias("cr"),
                                       pl.int_range(1, pl.len() + 1).over(who).alias("cn")).sort("t"))
    q = df.select("row", who, "block_time").sort("block_time")
    j = q.join_asof(s.select(who, "t", "cp", "cr", "cn"), left_on="block_time", right_on="t", by=who, strategy="backward")
    return j.select("row", pl.col("cn").fill_null(0).alias(f"{prefix}_n"),
                    (pl.col("cp") / pl.col("cr")).alias(f"{prefix}_roi"))


def features(sport: str) -> pl.DataFrame:
    req, fills = _universe(sport)
    s = _signals(req, fills).with_row_index("row")
    s = s.with_columns((pl.col("last_start") + SETTLE_LAG).alias("settle_at"))
    ct = pl.read_parquet(PROCESSED / "combo_trades.parquet", columns=[*KEY, "requester", "n_legs", "same_game", "indep_fv", "leg_types", "n_maker_fills"])
    s = s.join(ct, on=KEY, how="left")
    # maker history over all their fills; requester history over their requests
    s = s.join(_settled_history(s, "maker", "pnl_assume", "risk", "maker"), on="row", how="left")
    rq = (req.join(ct.select(*KEY, "requester"), on=KEY).with_row_index("row")
          .with_columns((pl.col("last_start") + SETTLE_LAG).alias("settle_at"),
                        (pl.col("shares") * pl.col("yes_settlement")).alias("payout")))
    tr = pl.read_parquet(PROCESSED / "combo_trades.parquet", columns=[*KEY, "usd"])
    rq = rq.join(tr, on=KEY).with_columns((pl.col("payout") - pl.col("usd")).alias("rpnl"))
    rh = _settled_history(rq, "requester", "rpnl", "usd", "req").join(rq.select("row", *KEY), on="row").drop("row")
    s = s.join(rh, on=KEY, how="left")
    picked = pl.read_csv(ROOT / "reports" / "scenarios" / "picked.csv").filter(pl.col("sport") == "nfl")["maker"].to_list()
    props = pl.col("leg_types").list.eval(~pl.element().is_in(["moneyline", "spreads", "totals"])).list.any()
    return (s.filter(pl.col("label").is_in(["pregame", "halftime"]), pl.col("sec_shares") > 0)
            .with_columns(
                pl.col("block_time").dt.date().alias("day"),
                ((pl.col("last_start") - pl.col("block_time")).dt.total_minutes() / 60).alias("hours"),
                ((pl.col("l_time") - pl.col("block_time")).dt.total_seconds() / 60).alias("delay_min"),
                (pl.col("maker_yes") / pl.col("indep_fv")).alias("markup"),
                props.alias("props"), pl.col("maker").is_in(picked).alias("top15")))


BUCKETS = {
    "size": ("risk", [100, 500, 1000, 5000], ["<$100", "$100-500", "$500-1k", "$1k-5k", ">=$5k"]),
    "price": ("maker_yes", [0.10, 0.30, 0.60], ["<10c", "10-30c", "30-60c", ">=60c"]),
    "legs": ("n_legs", [2.5, 4.5, 7.5], ["2", "3-4", "5-7", "8+"]),
    "markup": ("markup", [0.9, 1.0, 1.1, 1.3], ["<0.9x fair", "0.9-1.0x", "1.0-1.1x", "1.1-1.3x", ">=1.3x"]),
    "hours": ("hours", [1, 6, 24], ["<1h", "1-6h", "6-24h", ">=24h"]),
    "delay": ("delay_min", [5, 60, 24 * 60], ["<5 min", "5-60 min", "1-24 h", ">=24 h"]),
    "makers": ("n_maker_fills", [1.5], ["1 maker", "2+ makers"]),
    "maker_n": ("maker_n", [10, 100], ["<10 settled", "10-99", "100+"]),
    "maker_roi": ("maker_roi", [-0.05, 0.05], ["<= -5%", "-5..+5%", "> +5%"]),
    "requester": ("req_roi", [-0.2], ["requester <= -20%", "requester > -20%"]),
}


def _labelled(f: pl.DataFrame) -> pl.DataFrame:
    cols = []
    for name, (col, br, labels) in BUCKETS.items():
        e = pl.col(col).cut(br, labels=labels).cast(pl.Utf8)
        if name == "requester":
            e = pl.when(pl.col("req_n") < 5).then(pl.lit("requester new (<5 settled)")).otherwise(e)
        if name == "maker_roi":
            e = pl.when(pl.col("maker_n") < 10).then(pl.lit("maker <10 settled")).otherwise(e)
        cols.append(e.alias(f"f_{name}"))
    cols += [pl.col("same_game").cast(pl.Utf8).replace({"true": "same-game", "false": "multi-game"}).alias("f_same_game"),
             pl.col("props").cast(pl.Utf8).replace({"true": "has props", "false": "lines only"}).alias("f_props"),
             pl.col("top15").cast(pl.Utf8).replace({"true": "top-15 maker", "false": "other maker"}).alias("f_top15"),
             pl.col("label").alias("f_window"), pl.lit("all").alias("f_all")]
    return f.with_columns(cols)


def _stat(d: pl.DataFrame, rng) -> dict:
    r = d["ret_per_risk"].to_numpy()
    if len(r) == 0:
        return {"copies": 0, "ret": None, "lo": None, "hi": None, "days": 0}
    u, inv = np.unique(d["day"].to_numpy(), return_inverse=True)
    S, N = np.bincount(inv, r), np.bincount(inv)
    lo = hi = None
    if len(u) >= 3:
        idx = rng.integers(0, len(u), (2000, len(u)))
        v = S[idx].sum(1) / N[idx].sum(1)
        lo, hi = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
    return {"copies": len(r), "ret": float(r.mean()), "lo": lo, "hi": hi, "days": len(u)}


def run() -> None:
    rng = np.random.default_rng(20261113)
    data = {s: _labelled(features(s)) for s in ("nfl", "nba")}
    rows = []
    fcols = [c for c in data["nfl"].columns if c.startswith("f_")]
    for fc in fcols:
        for val in sorted(set(data["nfl"][fc].drop_nulls().to_list()) | set(data["nba"][fc].drop_nulls().to_list())):
            row = {"filter": fc[2:], "value": val}
            for tag, (sport, weeks) in [("disc", DISCOVERY), ("hold_nfl", HOLDOUTS[0]), ("hold_nba", HOLDOUTS[1])]:
                d = data[sport].filter(pl.col("week").is_in(weeks), pl.col(fc) == val)
                st = _stat(d, rng)
                row |= {f"{tag}_{k}": v for k, v in st.items()}
            rows.append(row)
    out = pl.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_csv(OUT / "filters.csv")
    pl.Config.set_tbl_rows(80); pl.Config.set_tbl_width_chars(220); pl.Config.set_tbl_cols(16)
    show = out.select("filter", "value", "disc_copies", "disc_ret", "disc_lo", "disc_hi", "hold_nfl_copies", "hold_nfl_ret",
                      "hold_nba_copies", "hold_nba_ret").with_columns(pl.col(pl.Float64).round(3))
    print(show)


if __name__ == "__main__":
    run()
