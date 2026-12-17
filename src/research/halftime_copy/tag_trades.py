"""Tag maker-side combo fills with game, week, and halftime bucket.

Primary (plan): same-game all-NFL during HT — empirically tiny (~dozens of fills).
Research universe: all-NFL maker fills where ≥1 leg's game is in a confident HT window.
"""
from __future__ import annotations

import polars as pl

from src.paths import PROCESSED
from src.research.halftime_copy.halftime import bucket_expr, load_intervals
from src.research.halftime_copy.paths_util import HT_PROC, ensure_dirs


def _ht_settlements() -> pl.DataFrame:
    """Settlements with ≥1 leg whose game is at confident HT at block_time."""
    legs = pl.read_parquet(PROCESSED / "combo_trade_legs.parquet").select(
        "tx_hash", "settlement_idx", "block_time", "game_id", "kickoff_utc", "leg_price"
    )
    ht = load_intervals().filter(pl.col("ht_confident")).select(
        "game_id", "week", "ht_start", "ht_end", "ht_secs",
        "ht_home_score", "ht_away_score", "ht_score_diff_home", "ht_total_score",
        "ht_home_wp", "ht_vegas_home_wp",
    )
    # one row per (settlement, game) that is in HT; prefer same-game later
    hit = (
        legs.join(ht, on="game_id", how="inner")
        .filter(pl.col("block_time") >= pl.col("ht_start"), pl.col("block_time") < pl.col("ht_end"))
        .with_columns(pl.lit(True).alias("ht_confident"))
        .with_columns(bucket_expr().alias("ht_bucket"))
    )
    # choose primary HT game per settlement: if multiple, keep the one with most legs in that game
    ranked = (
        hit.group_by("tx_hash", "settlement_idx", "game_id")
        .agg(
            pl.len().alias("n_legs_in_game_ht"),
            pl.col("week").first(),
            pl.col("ht_start").first(),
            pl.col("ht_end").first(),
            pl.col("ht_secs").first(),
            pl.col("ht_confident").first(),
            pl.col("ht_bucket").first(),
            pl.col("ht_home_score").first(),
            pl.col("ht_away_score").first(),
            pl.col("ht_score_diff_home").first(),
            pl.col("ht_total_score").first(),
            pl.col("ht_home_wp").first(),
            pl.col("ht_vegas_home_wp").first(),
            pl.col("kickoff_utc").first(),
        )
        .sort("n_legs_in_game_ht", descending=True)
        .unique(["tx_hash", "settlement_idx"], keep="first")
    )
    return ranked


def maker_fills_enriched() -> pl.DataFrame:
    fills = pl.read_parquet(PROCESSED / "chain" / "combo_fills.parquet").filter(
        ~pl.col("is_taker_side")
    )
    trades = pl.read_parquet(PROCESSED / "combo_trades.parquet").select(
        "tx_hash", "settlement_idx", "same_game", "nfl_class", "n_legs", "yes_price",
        "yes_settlement", "all_legs_resolved", "indep_fv", "price_minus_indep",
        "requester", "requester_outcome", "shares", "usd", "fee", "protocol_fee",
        "any_leg_in_game", "block_time",
    )
    # drop fills' usd/shares conflict — keep fill-level
    trades = trades.drop("shares", "usd")
    ht_setts = _ht_settlements()
    key = ["tx_hash", "settlement_idx"]
    m = (
        fills.join(trades, on=key, how="inner")
        .join(ht_setts, on=key, how="inner")  # research universe = HT-overlapping settlements only
        .with_columns(
            (pl.col("usd") / pl.col("shares")).alias("fill_px"),
            pl.when(pl.col("outcome_index") == 0)
            .then(pl.col("yes_settlement"))
            .otherwise(1 - pl.col("yes_settlement"))
            .alias("side_settle"),
            pl.col("block_time").dt.date().alias("day"),
        )
        .with_columns(
            pl.when(pl.col("side") == "BUY")
            .then(pl.col("shares") * pl.col("side_settle") - pl.col("usd"))
            .otherwise(pl.col("usd") - pl.col("shares") * pl.col("side_settle"))
            .alias("maker_pnl"),
            pl.when(pl.col("side") == "BUY")
            .then(pl.col("usd"))
            .otherwise(pl.col("shares") - pl.col("usd"))
            .alias("maker_risk"),
            pl.when(pl.col("outcome_index") == 0)
            .then(pl.col("fill_px"))
            .otherwise(1 - pl.col("fill_px"))
            .alias("yes_fill_px"),
            pl.when((pl.col("side") == "BUY") & (pl.col("outcome_index") == 0))
            .then(1)
            .when((pl.col("side") == "SELL") & (pl.col("outcome_index") == 0))
            .then(-1)
            .when((pl.col("side") == "BUY") & (pl.col("outcome_index") == 1))
            .then(-1)
            .otherwise(1)
            .alias("yes_sign"),
            (
                pl.col("same_game")
                & (pl.col("nfl_class") == "all_nfl")
                & pl.col("ht_confident")
            ).alias("primary_ht"),
            (
                (pl.col("nfl_class") == "all_nfl") & pl.col("ht_confident")
            ).alias("research_ht"),
            pl.lit(True).alias("in_halftime"),
        )
    )
    ensure_dirs()
    m.write_parquet(HT_PROC / "maker_fills_tagged.parquet")
    # coverage summary
    from src.research.halftime_copy.paths_util import REPORTS
    REPORTS.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([{
        "ht_settlements": ht_setts.height,
        "maker_fills_ht": m.height,
        "research_ht": m.filter(pl.col("research_ht")).height,
        "primary_same_game_ht": m.filter(pl.col("primary_ht")).height,
    }]).write_csv(REPORTS / "ht_coverage.csv")
    return m


def load_tagged() -> pl.DataFrame:
    path = HT_PROC / "maker_fills_tagged.parquet"
    if not path.exists():
        return maker_fills_enriched()
    return pl.read_parquet(path)


if __name__ == "__main__":
    m = maker_fills_enriched()
    print(m.group_by("research_ht", "primary_ht", "ht_bucket").len().sort("len", descending=True))
    print("research", m.filter(pl.col("research_ht")).height, "primary", m.filter(pl.col("primary_ht")).height)
