"""Simulate copying maker economic exposure after observed fills.

Same-price copy is an optimistic benchmark. Delayed / slipped prices use subsequent
independence FV (product of leg mids) as the only available combo price proxy.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.research.halftime_copy import DELAYS_S, PROTOCOL_FEE_RATE
from src.research.halftime_copy.markouts import load_markouts
from src.research.halftime_copy.paths_util import HT_PROC, REPORTS, ensure_dirs


def _exec_price(yes_fill: pl.Expr, fv_after: pl.Expr, mode: str) -> pl.Expr:
    """Price at which we buy the same YES-side exposure as the maker's economic position.

    Maker yes_sign: +1 means maker is long YES → we also want long YES → we BUY YES.
    If maker short YES, we SELL YES / BUY NO. We report PnL in YES-share units of size `stake`.
    """
    if mode == "maker_px":
        return yes_fill
    if mode == "mid_after_delay":
        return fv_after
    if mode == "conservative_slip":
        # adverse 2c vs mid toward paying more for the side we want
        return None  # handled below
    if mode == "moderate_slip":
        return None
    raise ValueError(mode)


def simulate_copies(
    fills: pl.DataFrame | None = None,
    stake: float = 100.0,
    as_taker: bool = True,
) -> pl.DataFrame:
    """Expand each primary HT fill across delay × price-mode grid."""
    f = load_markouts() if fills is None else fills
    f = f.filter(pl.col("research_ht"), pl.col("all_legs_resolved"), pl.col("side_settle").is_not_null())
    # map delay → nearest markout horizon column for mid proxy
    delay_to_col = {
        0: "yes_fill_px",  # optimistic: same as maker
        1: "indep_fv_t60",
        2: "indep_fv_t60",
        5: "indep_fv_t60",
        10: "indep_fv_t60",
        30: "indep_fv_t60",
        60: "indep_fv_t60",
    }
    rows = []
    modes = ["maker_px", "mid_after_delay", "conservative_slip", "moderate_slip"]
    for delay in DELAYS_S:
        col = delay_to_col[delay]
        base = f.with_columns(
            pl.when(delay == 0)
            .then(pl.col("yes_fill_px"))
            .otherwise(pl.col(col))
            .alias("mid_px")
        ).filter(pl.col("mid_px").is_not_null())
        for mode in modes:
            if mode == "maker_px":
                if delay != 0:
                    continue  # maker_px only meaningful at delay 0 as optimistic benchmark
                px = pl.col("yes_fill_px")
            elif mode == "mid_after_delay":
                px = pl.col("mid_px")
            elif mode == "moderate_slip":
                # pay 1c worse than mid in the direction we trade
                px = pl.when(pl.col("yes_sign") > 0).then(pl.col("mid_px") + 0.01).otherwise(
                    pl.col("mid_px") - 0.01
                )
            else:  # conservative 3c
                px = pl.when(pl.col("yes_sign") > 0).then(pl.col("mid_px") + 0.03).otherwise(
                    pl.col("mid_px") - 0.03
                )
            g = base.with_columns(
                px.clip(0.01, 0.99).alias("copy_yes_px"),
                pl.lit(delay).alias("delay_s"),
                pl.lit(mode).alias("price_mode"),
            )
            # We take same economic side as maker: if yes_sign>0 buy YES, else sell YES.
            # Stake dollars of collateral on the side we buy.
            # BUY YES: stake = shares * px; pnl = shares*(settle - px) - fee
            # SELL YES (= BUY NO): stake = shares*(1-px); settle_no = 1-yes_settle;
            #   pnl = shares*((1-yes_settle) - (1-px)) - fee = shares*(px - yes_settle) - fee
            g = g.with_columns(
                pl.when(pl.col("yes_sign") > 0)
                .then(pl.col("copy_yes_px"))
                .otherwise(1 - pl.col("copy_yes_px"))
                .alias("buy_px"),
                pl.when(pl.col("yes_sign") > 0)
                .then(pl.col("yes_settlement"))
                .otherwise(1 - pl.col("yes_settlement"))
                .alias("buy_settle"),
            ).with_columns(
                (pl.lit(stake) / pl.col("buy_px")).alias("copy_shares"),
            ).with_columns(
                (
                    pl.when(as_taker)
                    .then(pl.col("copy_shares") * PROTOCOL_FEE_RATE * pl.col("buy_px") * (1 - pl.col("buy_px")))
                    .otherwise(0.0)
                ).alias("copy_fee"),
            ).with_columns(
                (
                    pl.col("copy_shares") * (pl.col("buy_settle") - pl.col("buy_px")) - pl.col("copy_fee")
                ).alias("copy_pnl"),
                pl.lit(stake).alias("copy_stake"),
            )
            keep = [
                "tx_hash", "settlement_idx", "maker", "game_id", "week", "day", "block_time",
                "ht_bucket", "n_legs", "usd", "yes_fill_px", "yes_sign", "indep_fv",
                "score_roi_ht", "score_composite", "score_pnl", "score_roi", "score_recent",
                "score_radj", "hist_n", "hist_ht_n",
                "delay_s", "price_mode", "copy_yes_px", "copy_pnl", "copy_stake", "copy_fee",
                "buy_px", "buy_settle", "primary_ht", "research_ht",
            ]
            rows.append(g.select([c for c in keep if c in g.columns]))
    # is_mm_candidate may be missing if not joined — add from wallet stats if needed
    out = pl.concat(rows)
    from src.research.halftime_copy.wallets import load_wallet_stats
    w = load_wallet_stats().select("maker", "is_mm_candidate")
    if "is_mm_candidate" in out.columns:
        out = out.drop("is_mm_candidate")
    out = out.join(w, on="maker", how="left")
    ensure_dirs()
    out.write_parquet(HT_PROC / "copy_sim.parquet")
    return out


def delay_sensitivity(sim: pl.DataFrame | None = None) -> pl.DataFrame:
    s = pl.read_parquet(HT_PROC / "copy_sim.parquet") if sim is None else sim
    # optimistic delay0 maker_px vs execution modes
    g = s.group_by("delay_s", "price_mode").agg(
        pl.len().alias("trades"),
        pl.col("copy_pnl").sum().alias("pnl"),
        (pl.col("copy_pnl").sum() / pl.col("copy_stake").sum()).alias("roi"),
        (pl.col("copy_pnl") > 0).mean().alias("win_rate"),
        pl.col("copy_pnl").mean().alias("avg_pnl"),
    ).sort("price_mode", "delay_s")
    ensure_dirs()
    g.write_csv(REPORTS / "delay_sensitivity.csv")
    return g


def load_sim() -> pl.DataFrame:
    path = HT_PROC / "copy_sim.parquet"
    if not path.exists():
        return simulate_copies()
    return pl.read_parquet(path)


if __name__ == "__main__":
    s = simulate_copies()
    print(delay_sensitivity(s))
