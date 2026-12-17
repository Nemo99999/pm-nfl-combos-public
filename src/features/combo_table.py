"""Build the combo trade table: one row per RFQ settlement, plus a per-leg table.

Inputs (data/processed): chain/combo_fills, chain/combo_settlements, combo_legs,
leg_markets, leg_tokens, leg_prices, nfl_games.

Outputs:
  combo_trades.parquet      one row per settlement (requester trade)
  combo_trade_legs.parquet  one row per (settlement, leg) with the leg's price at trade time

Leg price at trade time (no lookahead): the latest 1-minute CLOB point with
ts <= block_time - PRICE_LAG. PRICE_LAG = 60 s because the API does not document whether a
point at t summarises [t, t+60); requiring a full minute keeps every price strictly in the past.

Run: python -m src.features.combo_table
"""
from __future__ import annotations

from datetime import timedelta

import polars as pl

from src.paths import PROCESSED

PRICE_LAG = timedelta(seconds=60)
PROTOCOL_FEE_RATE = 0.05  # docs.polymarket.com/trading/fees, Combos row (retrieved 2026-10-27)
GAME_KEY = r"^nfl-([a-z]+)-([a-z]+)-(\d{4}-\d{2}-\d{2})"


def protocol_fee(shares: pl.Expr, price: pl.Expr) -> pl.Expr:
    return (shares * PROTOCOL_FEE_RATE * price * (1 - price)).round(5)


def asof_leg_prices(trade_legs: pl.DataFrame, prices: pl.DataFrame,
                    by: str = "clob_token_id") -> pl.DataFrame:
    """Attach the latest price with ts <= block_time - PRICE_LAG for each (trade, leg)."""
    left = trade_legs.with_columns((pl.col("block_time") - PRICE_LAG).alias("price_cutoff"))
    joined = left.sort("price_cutoff").join_asof(
        prices.sort("ts"),
        left_on="price_cutoff",
        right_on="ts",
        by=by,
        strategy="backward",
    )
    return joined.rename({"ts": "leg_price_ts", "price": "leg_price"}).with_columns(
        pl.col("leg_price").cast(pl.Float64),
        (pl.col("block_time") - pl.col("leg_price_ts")).dt.total_seconds().alias("leg_price_age_s"),
    )


def nfl_game_ids(games: pl.DataFrame) -> pl.DataFrame:
    """Polymarket game key (nfl-<away>-<home>-<UTC kickoff date>) -> nflverse game_id."""
    return games.select(
        pl.format(
            "nfl-{}-{}-{}",
            pl.col("away_team").str.to_lowercase(),
            pl.col("home_team").str.to_lowercase(),
            pl.col("kickoff_utc").dt.strftime("%Y-%m-%d"),
        ).alias("game_key"),
        "game_id", "season", "week", "kickoff_utc",
    )


def build() -> tuple[pl.DataFrame, pl.DataFrame]:
    P = PROCESSED
    fills = pl.read_parquet(P / "chain" / "combo_fills.parquet")
    sett = pl.read_parquet(P / "chain" / "combo_settlements.parquet")
    legs = pl.read_parquet(P / "combo_legs.parquet")
    lm = pl.read_parquet(P / "leg_markets.parquet").select(
        "condition_id", "sportsMarketType", "line", "question")
    tok = pl.read_parquet(P / "leg_tokens.parquet").select("leg_position_id", "clob_token_id")
    prices = pl.read_parquet(P / "leg_prices.parquet")
    price_tokens = pl.read_parquet(P / "leg_price_tokens.parquet")
    tok = tok.join(price_tokens, on="clob_token_id", how="left")
    games = nfl_game_ids(pl.read_parquet(P / "nfl_games.parquet"))
    key = ["tx_hash", "settlement_idx"]

    # --- requester side (aggregate taker fill) -------------------------------------------
    taker = fills.filter(pl.col("is_taker_side")).select(
        *key, "combo_condition_id", "block_time", pl.col("maker").alias("requester"),
        pl.col("outcome_index").alias("requester_outcome"), "shares", "usd",
        pl.col("price").alias("requester_price"), "fee", "builder",
    )
    # price of the combo YES side (all legs win), whichever side the requester took
    taker = taker.with_columns(
        pl.when(pl.col("requester_outcome") == 0).then(pl.col("requester_price"))
        .otherwise(1 - pl.col("requester_price")).alias("yes_price"),
        protocol_fee(pl.col("shares"), pl.col("requester_price")).alias("protocol_fee"),
    ).with_columns((pl.col("fee") - pl.col("protocol_fee")).clip(lower_bound=0).alias("builder_fee"))

    makers = fills.filter(~pl.col("is_taker_side")).group_by(key).agg(
        pl.len().alias("n_maker_fills"),
        pl.col("maker").unique().alias("maker_wallets"),
        pl.col("shares").sum().alias("maker_shares"),
        ((pl.col("price") * pl.col("shares")).sum() / pl.col("shares").sum()).alias("maker_vwap_price"),
        pl.col("price").min().alias("maker_price_min"),
        pl.col("price").max().alias("maker_price_max"),
    )

    # --- legs -------------------------------------------------------------------------
    leg_tbl = (
        legs.join(lm, on="condition_id", how="left")
        .join(tok, on="leg_position_id", how="left")
        .with_columns(pl.col("event_slug").str.extract(r"(nfl-[a-z]+-[a-z]+-\d{4}-\d{2}-\d{2})")
                      .alias("game_key"))
        .join(games, on="game_key", how="left")
    )
    # final payout of the selected outcome; NULL until the leg resolves
    leg_tbl = leg_tbl.with_columns(
        pl.when(pl.col("resolved")).then(pl.col("final_price")).alias("leg_payout")
    )
    per_combo = leg_tbl.group_by("combo_condition_id").agg(
        pl.len().alias("n_legs"),
        pl.col("is_nfl").sum().alias("n_nfl_legs"),
        pl.col("game_key").drop_nulls().n_unique().alias("n_nfl_games"),
        pl.col("sportsMarketType").drop_nulls().sort().alias("leg_types"),
        (pl.col("leg_payout") == 0).any().alias("any_leg_lost"),
        pl.col("leg_payout").is_not_null().all().alias("all_legs_resolved"),
        pl.col("leg_payout").product().alias("payout_if_all_resolved"),
    ).with_columns(
        pl.when(pl.col("n_nfl_legs") == 0).then(pl.lit("no_nfl"))
        .when(pl.col("n_nfl_legs") == pl.col("n_legs")).then(pl.lit("all_nfl"))
        .otherwise(pl.lit("mixed")).alias("nfl_class"),
        (pl.col("n_nfl_games") == 1).alias("same_game"),
        # YES pays the product of leg payouts; decided as soon as any leg loses
        pl.when(pl.col("any_leg_lost")).then(0.0)
        .when(pl.col("all_legs_resolved")).then(pl.col("payout_if_all_resolved"))
        .alias("yes_settlement"),
    ).drop("payout_if_all_resolved")

    # --- leg prices at trade time --------------------------------------------------------
    trade_legs = taker.select(*key, "combo_condition_id", "block_time").join(
        leg_tbl.select("combo_condition_id", "leg_idx", "leg_position_id", "clob_token_id", "token_idx",
                       "condition_id", "outcome", "sportsMarketType", "line", "question",
                       "game_key", "game_id", "kickoff_utc", "is_nfl", "leg_payout"),
        on="combo_condition_id",
    )
    trade_legs = asof_leg_prices(trade_legs, prices, by="token_idx").with_columns(
        (pl.col("block_time") >= pl.col("kickoff_utc")).alias("in_game")
    )
    indep = trade_legs.group_by(key).agg(
        pl.col("leg_price").product().alias("indep_fv"),
        pl.col("leg_price").is_null().sum().alias("n_legs_no_price"),
        pl.col("leg_price_age_s").max().alias("max_leg_price_age_s"),
        pl.col("in_game").any().alias("any_leg_in_game"),
    )

    trades = (
        taker.join(makers, on=key, how="left")
        .join(per_combo, on="combo_condition_id", how="left")
        # conditions with no legs on-chain (getLegs empty) are not combos
        .with_columns(pl.col("nfl_class").fill_null("not_combo"))
        .join(indep, on=key, how="left")
        .with_columns(
            # NULL when any leg lacks a price (e.g. non-NFL legs, not fetched)
            pl.when(pl.col("n_legs_no_price") == 0).then(pl.col("indep_fv")).alias("indep_fv"),
        )
        .with_columns((pl.col("yes_price") - pl.col("indep_fv")).alias("price_minus_indep"))
        .sort("block_time")
    )
    trades.write_parquet(P / "combo_trades.parquet")
    trade_legs.write_parquet(P / "combo_trade_legs.parquet")
    print(f"combo_trades={trades.height} combo_trade_legs={trade_legs.height}")
    return trades, trade_legs


if __name__ == "__main__":
    build()
