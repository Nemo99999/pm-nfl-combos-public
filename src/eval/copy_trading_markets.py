"""Copy-trading test on Polymarket's single-game NFL markets: do weeks 1-5 winners keep winning?

Unit = a wallet's net PREGAME bet on one market (fills before kickoff, both sides of the market
netted): direction = sign of net exposure to outcome 0, entry = the wallet's volume-weighted price
in that direction. Wallet P&L holds every fill to settlement (exact also under splits/merges:
sum over fills of shares x (payout - price) for buys, shares x (price - payout) for sells);
capital = cost of buys + collateral of sells (shares x (1 - price)).

Selection: wallets with >= MIN_BETS market-bets and >= MIN_CAPITAL in FORMATION weeks, ranked by
P&L or ROI there. Copying in EVALUATION weeks: $BET on each of their market-bets, at their entry
price plus SLIPPAGE (0 = upper bound: a copier trades after them), paying the market's listed taker
fee. CIs resample games. Baselines: every qualifying wallet, and every wallet.
Outputs: reports/copy_trading/{persistence,copy_results}.csv
Run: python -m src.eval.copy_trading_markets
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.paths import PROCESSED, ROOT

FORMATION, EVALUATION = [1, 2, 3, 4, 5], [6, 7, 8, 9]
MIN_BETS, MIN_CAPITAL = 10, 1000.0
BET = 100.0
SLIPPAGE = [0.0, 0.01, 0.02]
REPORT = ROOT / "reports" / "copy_trading"
SEED = 20261105


def bets(trades: pl.DataFrame, mk: pl.DataFrame, pregame: bool = True) -> pl.DataFrame:
    """One row per (wallet, market): net direction, entry price, P&L, capital (pregame fills by default)."""
    pay = mk.select("token_id", pl.col("final_price").alias("pay"))
    t = (trades.filter(pl.col("ts") < pl.col("kickoff_utc")) if pregame else trades)
    t = (t
         .join(pay, on="token_id")
         .with_columns(
             # exposure to outcome 0 and the equivalent outcome-0 price of each fill
             (pl.when((pl.col("side") == "BUY") == (pl.col("outcome_index") == 0)).then(1.0).otherwise(-1.0) * pl.col("size")).alias("d0"),
             pl.when(pl.col("outcome_index") == 0).then(pl.col("price")).otherwise(1 - pl.col("price")).alias("p0"),
             pl.when(pl.col("side") == "BUY").then(pl.col("size") * (pl.col("pay") - pl.col("price")))
             .otherwise(pl.col("size") * (pl.col("price") - pl.col("pay"))).alias("pnl"),
             pl.when(pl.col("side") == "BUY").then(pl.col("size") * pl.col("price"))
             .otherwise(pl.col("size") * (1 - pl.col("price"))).alias("capital")))
    b = t.group_by("wallet", "condition_id", "game_id").agg(
        pl.col("d0").sum().alias("net0"), pl.col("pnl").sum(), pl.col("capital").sum(),
        pl.col("is_taker").any().alias("any_taker"),
        ((pl.col("p0") * pl.col("size")).filter(pl.col("d0") > 0).sum() / pl.col("size").filter(pl.col("d0") > 0).sum()).alias("vwap_long0"),
        ((pl.col("p0") * pl.col("size")).filter(pl.col("d0") < 0).sum() / pl.col("size").filter(pl.col("d0") < 0).sum()).alias("vwap_short0"))
    return b.filter(pl.col("net0").abs() > 1e-9)


def copy_pnl(b: pl.DataFrame, mk: pl.DataFrame, slip: float) -> pl.DataFrame:
    """$BET copy of each bet: buy outcome 0 at vwap_long0 + slip, or outcome 1 at 1 - vwap_short0 + slip."""
    m0 = mk.filter(pl.col("outcome_idx") == 0).select("condition_id", pl.col("final_price").alias("pay0"), "fee_rate")
    c = b.join(m0, on="condition_id").with_columns(
        pl.when(pl.col("net0") > 0).then(pl.col("vwap_long0")).otherwise(1 - pl.col("vwap_short0")).alias("px0"),
        pl.when(pl.col("net0") > 0).then(pl.col("pay0")).otherwise(1 - pl.col("pay0")).alias("pay"))
    c = c.with_columns((pl.col("px0") + slip).clip(0.001, 0.999).alias("px")).filter(pl.col("px0") < 0.99)
    sh = BET / pl.col("px")
    return c.with_columns(pl.lit(BET).alias("stake"),
                          (sh * pl.col("pay") - BET - sh * pl.col("fee_rate").fill_null(0.05) * pl.col("px") * (1 - pl.col("px"))).alias("copy_pnl"))


def boot(df: pl.DataFrame, num: str, den: str, reps: int = 2000) -> tuple[float, float]:
    a = df.group_by("game_id").agg(pl.col(num).sum().alias("n"), pl.col(den).sum().alias("d"))
    n, d = a["n"].to_numpy(), a["d"].to_numpy()
    idx = np.random.default_rng(SEED).integers(0, len(n), (reps, len(n)))
    v = n[idx].sum(1) / d[idx].sum(1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def run() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    trades = pl.read_parquet(PROCESSED / "nfl_trades.parquet")
    mk = pl.read_parquet(PROCESSED / "nfl_markets.parquet").filter(pl.col("resolved"))
    week = pl.read_parquet(PROCESSED / "nfl_games.parquet").select("game_id", "week")
    b = bets(trades, mk).join(week, on="game_id")
    form, ev = b.filter(pl.col("week").is_in(FORMATION)), b.filter(pl.col("week").is_in(EVALUATION))
    wf = form.group_by("wallet").agg(pl.len().alias("bets"), pl.col("pnl").sum(), pl.col("capital").sum()).with_columns(
        (pl.col("pnl") / pl.col("capital")).alias("roi"))
    q = wf.filter(pl.col("bets") >= MIN_BETS, pl.col("capital") >= MIN_CAPITAL)
    we = ev.group_by("wallet").agg(pl.len().alias("bets_eval"), pl.col("pnl").sum().alias("pnl_eval"),
                                   pl.col("capital").sum().alias("capital_eval")).with_columns(
        (pl.col("pnl_eval") / pl.col("capital_eval")).alias("roi_eval"))
    both = q.join(we, on="wallet")
    print(f"pregame market-bets: {b.height:,} by {b['wallet'].n_unique():,} wallets; qualifying in weeks 1-5: {q.height:,}; "
          f"active again in 6-9: {both.height:,}")
    rho_roi = both.select(pl.corr("roi", "roi_eval", method="spearman")).item()
    rho_pnl = both.select(pl.corr("pnl", "pnl_eval", method="spearman")).item()
    print(f"rank correlation weeks 1-5 vs 6-9: ROI {rho_roi:+.3f}, $ P&L {rho_pnl:+.3f}")
    quint = (both.with_columns(pl.col("roi").qcut(5, labels=["q1_worst", "q2", "q3", "q4", "q5_best"]).alias("quintile"))
             .group_by("quintile").agg(pl.len().alias("wallets"), pl.col("roi").median().alias("median_roi_form"),
                                       (pl.col("pnl_eval").sum() / pl.col("capital_eval").sum()).alias("pooled_roi_eval"),
                                       pl.col("capital_eval").sum()).sort("quintile"))
    quint.write_csv(REPORT / "persistence.csv")
    print(quint)

    groups = {f"top {k} by {by}": q.sort(col, descending=True).head(k)["wallet"]
              for k in (10, 25, 50, 100) for by, col in (("P&L", "pnl"), ("ROI", "roi"))}
    groups["all qualifying"] = q["wallet"]
    groups["every wallet"] = b["wallet"].unique()
    rows = []
    for slip in SLIPPAGE:
        cp = copy_pnl(ev, mk, slip)
        for name, ws in groups.items():
            for signal in ("all bets", "taker bets"):
                c = cp.filter(pl.col("wallet").is_in(ws.implode()))
                if signal == "taker bets":
                    c = c.filter(pl.col("any_taker"))
                if c.height == 0:
                    continue
                lo, hi = boot(c, "copy_pnl", "stake")
                rows.append({"group": name, "signal": signal, "slippage": slip, "copies": c.height,
                             "wallets": c["wallet"].n_unique(), "games": c["game_id"].n_unique(),
                             "roi": float(c["copy_pnl"].sum() / c["stake"].sum()), "roi_lo": lo, "roi_hi": hi})
    res = pl.DataFrame(rows)
    res.write_csv(REPORT / "copy_results.csv")
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_width_chars(200)
    print(res.filter(pl.col("signal") == "all bets").with_columns(pl.col("roi", "roi_lo", "roi_hi").round(3)))


if __name__ == "__main__":
    run()
