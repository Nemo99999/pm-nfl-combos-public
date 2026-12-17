"""Identify market-maker wallets vs directional traders from maker-side fills."""
from __future__ import annotations

import polars as pl

from src.research.halftime_copy.paths_util import HT_PROC, REPORTS, ensure_dirs
from src.research.halftime_copy.tag_trades import load_tagged


def wallet_stats(fills: pl.DataFrame | None = None) -> pl.DataFrame:
    f = load_tagged() if fills is None else fills
    # MM classification uses research HT all-NFL fills (not volume alone)
    f = f.filter(pl.col("research_ht"))
    settled = f.filter(pl.col("side_settle").is_not_null(), pl.col("all_legs_resolved"))
    base = f.group_by("maker").agg(
        pl.len().alias("n_fills"),
        pl.col("usd").sum().alias("usd_volume"),
        pl.col("maker_risk").sum().alias("risk"),
        pl.col("game_id").n_unique().alias("n_games"),
        pl.col("week").n_unique().alias("n_weeks"),
        pl.col("game_id").n_unique().alias("n_ht_games"),
        pl.col("primary_ht").sum().alias("n_primary_ht"),
        pl.col("research_ht").sum().alias("n_research_ht"),
        pl.col("usd").mean().alias("avg_size"),
        pl.col("usd").median().alias("med_size"),
        pl.col("n_legs").mean().alias("avg_legs"),
        (pl.col("side") == "BUY").mean().alias("buy_share"),
        (pl.col("yes_sign") > 0).mean().alias("long_yes_share"),
        pl.col("outcome_index").n_unique().alias("n_outcomes_traded"),
        pl.col("side").n_unique().alias("n_sides"),
    )
    pnl = settled.group_by("maker").agg(
        pl.col("maker_pnl").sum().alias("pnl_all"),
        pl.col("maker_risk").sum().alias("risk_settled"),
        pl.col("maker_pnl").sum().alias("pnl_ht"),
        pl.col("maker_risk").sum().alias("risk_ht"),
        pl.col("maker_pnl").filter(pl.col("primary_ht")).sum().alias("pnl_same_game_ht"),
        pl.col("maker_risk").filter(pl.col("primary_ht")).sum().alias("risk_same_game_ht"),
        pl.len().alias("n_settled"),
    )
    w = base.join(pnl, on="maker", how="left").with_columns(
        (pl.col("pnl_all") / pl.col("risk_settled")).alias("roi_all"),
        (pl.col("pnl_ht") / pl.col("risk_ht")).alias("roi_ht"),
        (pl.col("pnl_same_game_ht") / pl.col("risk_same_game_ht")).alias("roi_same_game_ht"),
        (pl.col("n_research_ht") / pl.col("n_fills")).alias("ht_fill_share"),
    )
    # Combo RFQ makers are often structurally one-sided (selling YES to requesters).
    # Label MM by multi-game maker presence + repeat activity — not volume alone, not two-sidedness.
    w = w.with_columns(
        (
            (pl.col("n_games") >= 5)
            & (pl.col("n_fills") >= 10)
            & (pl.col("n_weeks") >= 2)
        ).alias("is_mm_candidate"),
        (
            (pl.col("n_games") <= 2) & (pl.col("n_fills") <= 5)
        ).alias("looks_directional"),
    )
    ensure_dirs()
    w.write_parquet(HT_PROC / "wallet_stats.parquet")
    w.sort("pnl_ht", descending=True, nulls_last=True).head(50).write_csv(
        REPORTS / "wallet_leaderboard_ht.csv"
    )
    w.filter(pl.col("is_mm_candidate")).sort("pnl_all", descending=True, nulls_last=True).write_csv(
        REPORTS / "wallet_mm_candidates.csv"
    )
    return w


def load_wallet_stats() -> pl.DataFrame:
    path = HT_PROC / "wallet_stats.parquet"
    if not path.exists():
        return wallet_stats()
    return pl.read_parquet(path)


if __name__ == "__main__":
    w = wallet_stats()
    print(w.filter(pl.col("is_mm_candidate")).select(
        "maker", "n_fills", "n_games", "n_primary_ht", "pnl_ht", "roi_ht", "pnl_all", "roi_all"
    ).sort("pnl_ht", descending=True).head(15))
