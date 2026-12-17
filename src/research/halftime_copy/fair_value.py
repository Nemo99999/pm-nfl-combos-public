"""Independent probability filter using independence FV.

Uses precomputed indep_fv on combo_trades. Copula reprice of every HT fill is
expensive and prop mids are unreliable (assumptions #20); independence FV is the
primary model confirmation signal, with an explicit note in the research report.
"""
from __future__ import annotations

import polars as pl

from src.paths import PROCESSED
from src.research.halftime_copy import PROTOCOL_FEE_RATE


def attach_fv(sim_or_fills: pl.DataFrame) -> pl.DataFrame:
    """Attach indep_fv edge for the side we would buy when copying the maker."""
    t = pl.read_parquet(PROCESSED / "combo_trades.parquet").select(
        "tx_hash", "settlement_idx", "indep_fv", "yes_price", "price_minus_indep"
    )
    key = ["tx_hash", "settlement_idx"]
    drop = [c for c in ("indep_fv", "yes_price", "price_minus_indep") if c in sim_or_fills.columns]
    base = sim_or_fills.drop(drop) if drop else sim_or_fills
    out = base.join(t, on=key, how="left")

    px_col = "copy_yes_px" if "copy_yes_px" in out.columns else "yes_fill_px"
    out = out.with_columns(
        pl.when(pl.col("yes_sign") > 0)
        .then(pl.col("indep_fv") - pl.col(px_col))
        .otherwise(pl.col(px_col) - pl.col("indep_fv"))
        .alias("edge_pp"),
        (
            PROTOCOL_FEE_RATE
            * pl.when(pl.col("yes_sign") > 0)
            .then(pl.col(px_col) * (1 - pl.col(px_col)))
            .otherwise((1 - pl.col(px_col)) * pl.col(px_col))
        ).alias("fee_drag_pp"),
    ).with_columns((pl.col("edge_pp") - pl.col("fee_drag_pp")).alias("edge_net_pp"))
    return out


def try_copula_fv(df: pl.DataFrame) -> pl.DataFrame:
    """Placeholder: reuse indep_fv unless a batch-priced copula table is present."""
    path = PROCESSED / "halftime_copy" / "copula_fv.parquet"
    if path.exists():
        return df.join(pl.read_parquet(path), on=["tx_hash", "settlement_idx"], how="left")
    return df.with_columns(pl.col("indep_fv").alias("copula_fv"))
