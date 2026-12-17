"""Adverse-selection / markout analysis using leg mid products after fill time.

Combo RFQ books do not exist. Markouts use the product of leg CLOB mids (same independence
proxy as combo_table) at t+τ. This measures subsequent fair-value movement, not executable
combo fills.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from src.features.combo_table import PRICE_LAG
from src.paths import PROCESSED
from src.research.halftime_copy import MARKOUT_S
from src.research.halftime_copy.paths_util import HT_PROC, REPORTS, ensure_dirs
from src.research.halftime_copy.scores import load_scored


def _leg_mid_product_at(trade_legs: pl.DataFrame, prices: pl.DataFrame, horizon_s: int) -> pl.DataFrame:
    """Independence FV at block_time + horizon using no-lookahead lag on the asof."""
    left = trade_legs.with_columns(
        (pl.col("block_time") + pl.duration(seconds=horizon_s) - PRICE_LAG).alias("cutoff")
    )
    joined = left.sort("cutoff").join_asof(
        prices.sort("ts"),
        left_on="cutoff",
        right_on="ts",
        by="token_idx",
        strategy="backward",
    )
    return (
        joined.group_by("tx_hash", "settlement_idx")
        .agg(
            pl.col("price").product().alias(f"indep_fv_t{horizon_s}"),
            pl.col("price").is_null().sum().alias(f"n_miss_t{horizon_s}"),
        )
        .with_columns(
            pl.when(pl.col(f"n_miss_t{horizon_s}") == 0)
            .then(pl.col(f"indep_fv_t{horizon_s}"))
            .alias(f"indep_fv_t{horizon_s}")
        )
    )


def compute_markouts(scored: pl.DataFrame | None = None) -> pl.DataFrame:
    s = load_scored() if scored is None else scored
    legs = pl.read_parquet(PROCESSED / "combo_trade_legs.parquet").select(
        "tx_hash", "settlement_idx", "block_time", "token_idx", "leg_price"
    )
    prices = pl.read_parquet(PROCESSED / "leg_prices.parquet")
    key = ["tx_hash", "settlement_idx"]
    out = s
    for h in MARKOUT_S:
        mp = _leg_mid_product_at(legs, prices, h)
        out = out.join(mp.select(*key, f"indep_fv_t{h}"), on=key, how="left")
        # Mark-to-market vs independence FV: long YES (yes_sign=+1) gains when FV rises.
        out = out.with_columns(
            (
                pl.col("yes_sign")
                * (pl.col(f"indep_fv_t{h}") - pl.col("yes_fill_px"))
                * pl.col("shares")
            ).alias(f"markout_{h}s")
        )
    # settlement PnL already as maker_pnl
    ensure_dirs()
    out.write_parquet(HT_PROC / "maker_fills_markouts.parquet")
    # adverse selection summary by wallet on primary HT
    ht = out.filter(pl.col("research_ht"), pl.col("all_legs_resolved"))
    by_w = ht.group_by("maker").agg(
        pl.len().alias("n"),
        pl.col("maker_pnl").mean().alias("mean_settle_pnl"),
        pl.col("markout_60s").mean().alias("mean_m1"),
        pl.col("markout_300s").mean().alias("mean_m5"),
        pl.col("markout_900s").mean().alias("mean_m15"),
        (pl.col("markout_300s") < 0).mean().alias("frac_neg_m5"),
    ).sort("mean_m5")
    by_w.write_csv(REPORTS / "adverse_selection_by_wallet.csv")
    # overall: maker vs taker economic side
    summary = pl.DataFrame({
        "position": ["maker", "taker_opposite"],
        "mean_settle_pnl_per_share": [
            float((ht["maker_pnl"] / ht["shares"]).mean()),
            float((-ht["maker_pnl"] / ht["shares"]).mean()),
        ],
        "mean_markout_60s": [float(ht["markout_60s"].mean()), float((-ht["markout_60s"]).mean())],
        "mean_markout_300s": [float(ht["markout_300s"].mean()), float((-ht["markout_300s"]).mean())],
        "mean_markout_900s": [float(ht["markout_900s"].mean()), float((-ht["markout_900s"]).mean())],
        "n": [ht.height, ht.height],
    })
    summary.write_csv(REPORTS / "adverse_selection_summary.csv")
    return out


def load_markouts() -> pl.DataFrame:
    path = HT_PROC / "maker_fills_markouts.parquet"
    if not path.exists():
        return compute_markouts()
    return pl.read_parquet(path)


if __name__ == "__main__":
    m = compute_markouts()
    print(pl.read_csv(REPORTS / "adverse_selection_summary.csv"))
