"""Milestone I baseline: combo price vs independence fair value, and realized P&L.

Universe: all-NFL combos (every leg an NFL market) with a price for every leg.
  deviation  = combo YES price (pre-fee) - product of leg prices at trade time
  requester P&L = shares * (settlement of the side bought - price) - fee actually paid
  maker P&L     = sum over maker fills of shares * (settlement of their side - their price)
                  (makers pay no fee on combos)
Only trades whose legs have all resolved enter P&L (see `pnl`). CIs: bootstrap over NFL game-days (trades on the same day
share outcomes, so trade-level resampling would understate uncertainty).

Run: python -m src.eval.baseline
Writes reports/baseline_*.csv.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.paths import PROCESSED, ROOT

REPORTS = ROOT / "reports"
N_BOOT = 2000


def load_universe() -> pl.DataFrame:
    t = pl.read_parquet(PROCESSED / "combo_trades.parquet")
    return t.filter(pl.col("nfl_class") == "all_nfl", pl.col("indep_fv").is_not_null()).with_columns(
        pl.when(pl.col("same_game")).then(pl.lit("same_game")).otherwise(pl.lit("cross_game"))
        .alias("game_scope"),
        pl.when(pl.col("n_legs") >= 5).then(pl.lit("5+")).otherwise(pl.col("n_legs").cast(pl.Utf8))
        .alias("legs_bucket"),
        pl.when(pl.col("any_leg_in_game")).then(pl.lit("in_game")).otherwise(pl.lit("pregame"))
        .alias("timing"),
        pl.col("block_time").dt.date().alias("day"),
    )


def pnl(trades: pl.DataFrame) -> pl.DataFrame:
    fills = pl.read_parquet(PROCESSED / "chain" / "combo_fills.parquet").filter(~pl.col("is_taker_side"))
    key = ["tx_hash", "settlement_idx"]
    # every leg resolved: a combo with an unplayed leg is "settled" only once it has lost, so
    # including early-decided combos would admit losers before winners (survivorship bias)
    settled = trades.filter(pl.col("yes_settlement").is_not_null(), pl.col("all_legs_resolved"))
    side_settle = lambda o: pl.when(o == 0).then(pl.col("yes_settlement")).otherwise(1 - pl.col("yes_settlement"))
    maker = (
        fills.join(settled.select(*key, "yes_settlement"), on=key)
        .with_columns((pl.col("shares") * (side_settle(pl.col("outcome_index")) - pl.col("price")))
                      .alias("pnl"))
        .group_by(key).agg(pl.col("pnl").sum().alias("maker_pnl"))
    )
    return settled.join(maker, on=key, how="left").with_columns(
        (pl.col("shares") * (side_settle(pl.col("requester_outcome")) - pl.col("requester_price"))
         - pl.col("fee")).alias("requester_pnl"),
    )


def _boot_ci(df: pl.DataFrame, num: str, den: str, cluster: str = "day") -> tuple[float, float]:
    rng = np.random.default_rng(0)
    g = df.group_by(cluster).agg(pl.col(num).sum(), pl.col(den).sum())
    n, d = g[num].to_numpy(), g[den].to_numpy()
    if len(n) < 2:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(n), size=(N_BOOT, len(n)))
    ratios = n[idx].sum(1) / d[idx].sum(1)
    return float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))


def deviation_table(u: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    return u.group_by(by).agg(
        pl.len().alias("trades"),
        pl.col("usd").sum().round(0).alias("usd_volume"),
        pl.col("yes_price").mean().alias("mean_price"),
        pl.col("indep_fv").mean().alias("mean_indep_fv"),
        pl.col("price_minus_indep").mean().alias("mean_dev"),
        pl.col("price_minus_indep").median().alias("median_dev"),
        pl.col("price_minus_indep").quantile(0.1).alias("p10_dev"),
        pl.col("price_minus_indep").quantile(0.9).alias("p90_dev"),
        (pl.col("yes_price") / pl.col("indep_fv")).median().alias("median_price_ratio"),
    ).sort(by)


def pnl_table(p: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    rows = []
    for keys, g in p.group_by(by, maintain_order=True):
        lo, hi = _boot_ci(g, "requester_pnl", "usd")
        rows.append({**dict(zip(by, keys)), "trades": g.height, "days": g["day"].n_unique(),
                     "requester_stake": g["usd"].sum(), "fees": g["fee"].sum(),
                     "requester_pnl": g["requester_pnl"].sum(), "maker_pnl": g["maker_pnl"].sum(),
                     "requester_roi": g["requester_pnl"].sum() / g["usd"].sum(),
                     "requester_roi_ci_lo": lo, "requester_roi_ci_hi": hi,
                     "yes_hit_rate": g["yes_settlement"].mean(),
                     "mean_price": g["yes_price"].mean(), "mean_indep_fv": g["indep_fv"].mean()})
    return pl.DataFrame(rows).sort(by)


def calibration(p: pl.DataFrame) -> pl.DataFrame:
    """Log loss / Brier of the market price vs the independence FV against settlement."""
    y = p.filter(pl.col("yes_settlement").is_in([0.0, 1.0]))
    out = []
    for name in ("yes_price", "indep_fv"):
        q = y[name].clip(1e-4, 1 - 1e-4).to_numpy()
        o = y["yes_settlement"].to_numpy()
        out.append({"predictor": name, "n": len(o),
                    "log_loss": float(-np.mean(o * np.log(q) + (1 - o) * np.log(1 - q))),
                    "brier": float(np.mean((q - o) ** 2)), "mean_pred": float(q.mean()),
                    "hit_rate": float(o.mean())})
    return pl.DataFrame(out)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    u = load_universe()
    p = pnl(u)
    tables = {
        "deviation_overall": deviation_table(u.with_columns(pl.lit("all").alias("all")), ["all"]),
        "deviation_by_scope_legs": deviation_table(u, ["game_scope", "legs_bucket"]),
        "deviation_by_timing": deviation_table(u, ["timing", "game_scope"]),
        "pnl_overall": pnl_table(p.with_columns(pl.lit("all").alias("all")), ["all"]),
        "pnl_by_scope_legs": pnl_table(p, ["game_scope", "legs_bucket"]),
        "calibration": calibration(p),
    }
    for name, df in tables.items():
        df.write_csv(REPORTS / f"baseline_{name}.csv")
        with pl.Config(tbl_rows=40, tbl_cols=20, float_precision=4, tbl_width_chars=200):
            print(f"\n== {name}\n{df}")


if __name__ == "__main__":
    main()
