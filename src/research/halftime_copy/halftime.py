"""Derive exact halftime intervals from nflverse play-by-play.

HT start = last play in Q1/Q2 with non-null time_of_day (END QUARTER rows often lack it).
HT end   = first play in Q3+ with non-null time_of_day (typically 2H kickoff).
Games missing either bound are excluded from the primary universe.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from src.paths import PROCESSED, RAW
from src.research.halftime_copy.paths_util import HT_PROC, ensure_dirs

SEASON = 2026
MIN_HT_S, MAX_HT_S = 5 * 60, 30 * 60


def _pbp(season: int = SEASON) -> pl.DataFrame:
    path = RAW / "nflverse" / "pbp" / f"{season}.parquet"
    return pl.read_parquet(path)


def build_intervals(season: int = SEASON) -> pl.DataFrame:
    pbp = _pbp(season)
    timed = pbp.filter(pl.col("time_of_day").is_not_null()).with_columns(
        pl.col("time_of_day").str.to_datetime(time_zone="UTC").alias("tod")
    )
    h1 = (
        timed.filter(pl.col("qtr") <= 2)
        .sort("play_id")
        .group_by("game_id")
        .agg(
            pl.col("tod").last().alias("ht_start"),
            pl.col("total_home_score").last().alias("ht_home_score"),
            pl.col("total_away_score").last().alias("ht_away_score"),
            pl.col("home_wp").last().alias("ht_home_wp"),
            pl.col("vegas_home_wp").last().alias("ht_vegas_home_wp"),
        )
    )
    h2 = (
        timed.filter(pl.col("qtr") >= 3)
        .sort("play_id")
        .group_by("game_id")
        .agg(pl.col("tod").first().alias("ht_end"))
    )
    games = pl.read_parquet(PROCESSED / "nfl_games.parquet").filter(
        pl.col("season") == season, pl.col("game_type") == "REG"
    ).select("game_id", "week", "kickoff_utc", "home_team", "away_team")
    ht = (
        games.join(h1, on="game_id", how="left")
        .join(h2, on="game_id", how="left")
        .with_columns(
            (pl.col("ht_end") - pl.col("ht_start")).dt.total_seconds().alias("ht_secs"),
            (pl.col("ht_home_score") - pl.col("ht_away_score")).alias("ht_score_diff_home"),
            (pl.col("ht_home_score") + pl.col("ht_away_score")).alias("ht_total_score"),
        )
        .with_columns(
            (
                pl.col("ht_start").is_not_null()
                & pl.col("ht_end").is_not_null()
                & pl.col("ht_secs").is_between(MIN_HT_S, MAX_HT_S)
            ).alias("ht_confident")
        )
    )
    ensure_dirs()
    ht.write_parquet(HT_PROC / "halftime_intervals.parquet")
    return ht


def bucket_expr(block_time: str = "block_time", start: str = "ht_start", end: str = "ht_end") -> pl.Expr:
    """Classify a timestamp relative to an HT window into fine buckets."""
    secs = (pl.col(block_time) - pl.col(start)).dt.total_seconds()
    dur = (pl.col(end) - pl.col(start)).dt.total_seconds()
    return (
        pl.when(~pl.col("ht_confident") | pl.col(block_time).is_null())
        .then(pl.lit("unassigned"))
        .when((pl.col(block_time) < pl.col(start)) | (pl.col(block_time) >= pl.col(end)))
        .then(pl.lit("outside_ht"))
        .when(secs <= 120)
        .then(pl.lit("first_2m"))
        .when(secs <= 300)
        .then(pl.lit("first_5m"))
        .when(secs >= dur - 300)
        .then(pl.lit("final_5m"))
        .otherwise(pl.lit("middle"))
    )


def load_intervals() -> pl.DataFrame:
    path = HT_PROC / "halftime_intervals.parquet"
    if not path.exists():
        return build_intervals()
    return pl.read_parquet(path)


if __name__ == "__main__":
    ht = build_intervals()
    print(ht.group_by("ht_confident").len())
    print(ht.filter(pl.col("ht_confident")).select("ht_secs").describe())
