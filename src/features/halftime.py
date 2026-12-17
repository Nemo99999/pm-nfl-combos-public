"""Halftime windows per game from nflverse play-by-play wall-clock times (`time_of_day`, UTC).

q2_end   = snap time of the last second-quarter play; ht_start = q2_end + HT_START_LAG (that play is over)
q3_start = snap time of the second-half kickoff;    ht_end   = q3_start - HT_END_LEAD
All 121 games of 2026 weeks 1-8 have both times; halftime lasts 13-19 min (median 14).
"""
from __future__ import annotations

from datetime import timedelta

import polars as pl

from src.features.team_features import _read

HT_START_LAG = timedelta(seconds=60)
HT_END_LEAD = timedelta(seconds=30)


def windows(seasons=(2026,)) -> pl.DataFrame:
    p = (_read("pbp", seasons=list(seasons), columns=["game_id", "qtr", "play_id", "time_of_day"])
         .with_columns(pl.col("time_of_day").str.to_datetime(time_zone="UTC", strict=False).alias("tod"))
         .drop_nulls("tod").sort("play_id"))
    q2 = p.filter(pl.col("qtr") == 2).group_by("game_id").agg(pl.col("tod").last().alias("q2_end"))
    q3 = p.filter(pl.col("qtr") == 3).group_by("game_id").agg(pl.col("tod").first().alias("q3_start"))
    return (q2.join(q3, on="game_id")
            .with_columns((pl.col("q2_end") + HT_START_LAG).alias("ht_start"),
                          (pl.col("q3_start") - HT_END_LEAD).alias("ht_end"))
            .filter(pl.col("ht_end") > pl.col("ht_start")))
