"""Stoppage windows per game, from play-by-play wall-clock times (UTC).

NFL (nflverse `time_of_day` = snap time of each play; no explicit rows date quarter ends or the
two-minute warning, so both come from the game clock):
  q1_break / q3_break  last snap of Q1 (Q3) + PLAY_SECS  ->  first snap of Q2 (Q4) - LEAD
  two_min_h1 / two_min_h2  last Q2 (Q4) snap with > 2:00 on the clock + PLAY_SECS -> next snap - LEAD
                           (the clock stops at 2:00 for the warning and a TV break)
  halftime             as src/features/halftime.py (q2_end + 60 s -> q3_start - 30 s)
NBA (ESPN `wallclock` on every play, explicit End Period and timeout rows):
  q1_break / q3_break  End Period 1 (3) row  ->  first play of period 2 (4) - LEAD
  halftime             End Period 2 row  ->  first play of period 3 - LEAD
  timeout              Full/Short Timeout row -> next play with a later wallclock - LEAD
Windows shorter than MIN_SECS are dropped (no stoppage, or a clock error).
"""
from __future__ import annotations

from datetime import timedelta

import polars as pl

from src.features.halftime import windows as nfl_halftime
from src.features.team_features import _read
from src.paths import RAW

PLAY_SECS = timedelta(seconds=40)   # a snap's play is over (and the clock stopped) by then
LEAD = timedelta(seconds=20)        # stop before the next snap / play
MIN_SECS = 30
PM_TO_ESPN = {"gsw": "GS", "nop": "NO", "nyk": "NY", "sas": "SA", "uta": "UTAH", "was": "WSH"}


def _keep(w: pl.DataFrame) -> pl.DataFrame:
    return w.filter((pl.col("end") - pl.col("start")).dt.total_seconds() >= MIN_SECS)


def nfl_windows(seasons=(2026,)) -> pl.DataFrame:
    """game_id, kind, start, end."""
    p = (_read("pbp", seasons=list(seasons), columns=["game_id", "play_id", "qtr", "time_of_day", "quarter_seconds_remaining"])
         .with_columns(pl.col("time_of_day").str.to_datetime(time_zone="UTC", strict=False).alias("tod"))
         .drop_nulls("tod").sort("game_id", "play_id"))
    out = []
    for q in (1, 3):
        last = p.filter(pl.col("qtr") == q).group_by("game_id").agg(pl.col("tod").last().alias("a"))
        first = p.filter(pl.col("qtr") == q + 1).group_by("game_id").agg(pl.col("tod").first().alias("b"))
        out.append(last.join(first, on="game_id").select("game_id", pl.lit(f"q{q}_break").alias("kind"),
                                                         (pl.col("a") + PLAY_SECS).alias("start"), (pl.col("b") - LEAD).alias("end")))
    for q, name in ((2, "two_min_h1"), (4, "two_min_h2")):
        g = p.filter(pl.col("qtr") == q).with_columns(pl.col("tod").shift(-1).over("game_id").alias("next_tod"),
                                                      pl.col("quarter_seconds_remaining").shift(-1).over("game_id").alias("next_qsr"))
        cross = (g.filter(pl.col("quarter_seconds_remaining") > 120, pl.col("next_qsr") <= 120)
                 .group_by("game_id").agg(pl.col("tod").first().alias("a"), pl.col("next_tod").first().alias("b")))
        out.append(cross.select("game_id", pl.lit(name).alias("kind"), (pl.col("a") + PLAY_SECS).alias("start"),
                                (pl.col("b") - LEAD).alias("end")))
    ht = nfl_halftime(seasons).select("game_id", pl.lit("halftime").alias("kind"), pl.col("ht_start").alias("start"),
                                      pl.col("ht_end").alias("end"))
    return _keep(pl.concat(out + [ht]).drop_nulls())


def nba_games(season: int = 2027) -> pl.DataFrame:
    """ESPN games with start time and Polymarket's slug key (nba-<away>-<home>-<ET date>)."""
    s = pl.read_parquet(RAW / "nba" / f"schedule_{season}.parquet").filter(pl.col("status_type_completed"))
    inv = {v: k for k, v in PM_TO_ESPN.items()}
    return s.select(pl.col("game_id").cast(pl.Utf8).alias("espn_id"),
                    pl.col("date").str.to_datetime(time_zone="UTC").alias("start_utc"),
                    pl.col("away_abbreviation").alias("away"), pl.col("home_abbreviation").alias("home")).with_columns(
        (pl.lit("nba-") + pl.col("away").replace(inv).str.to_lowercase() + "-" + pl.col("home").replace(inv).str.to_lowercase()
         + "-" + pl.col("start_utc").dt.convert_time_zone("America/New_York").dt.strftime("%Y-%m-%d")).alias("slug"))


def nba_windows(season: int = 2027) -> pl.DataFrame:
    """espn_id, kind, start, end."""
    p = (pl.read_parquet(RAW / "nba" / f"pbp_{season}.parquet",
                         columns=["game_id", "sequence_number", "period_number", "type_text", "wallclock"])
         .with_columns(pl.col("game_id").cast(pl.Utf8).alias("espn_id"),
                       pl.col("wallclock").str.to_datetime(time_zone="UTC", strict=False).alias("wc"),
                       pl.col("sequence_number").cast(pl.Int64, strict=False).alias("seq"))
         .drop_nulls("wc").sort("espn_id", "seq"))
    out = []
    for per, kind in ((1, "q1_break"), (2, "halftime"), (3, "q3_break")):
        end_p = p.filter(pl.col("period_number") == per, pl.col("type_text") == "End Period").group_by("espn_id").agg(pl.col("wc").last().alias("a"))
        nxt = p.filter(pl.col("period_number") == per + 1).group_by("espn_id").agg(pl.col("wc").first().alias("b"))
        out.append(end_p.join(nxt, on="espn_id").select("espn_id", pl.lit(kind).alias("kind"), pl.col("a").alias("start"),
                                                        (pl.col("b") - LEAD).alias("end")))
    # timeouts: next play strictly later than the timeout row
    p = p.with_columns(pl.col("wc").alias("wc_row"))
    nxt = p.select("espn_id", "seq", pl.col("wc").alias("nwc"))
    to = p.filter(pl.col("type_text").str.contains("Timeout")).select("espn_id", "seq", "wc")
    to = (to.join(nxt, on="espn_id").filter(pl.col("seq_right") > pl.col("seq"), pl.col("nwc") > pl.col("wc"))
          .group_by("espn_id", "seq").agg(pl.col("wc").first().alias("a"), pl.col("nwc").min().alias("b")))
    out.append(to.select("espn_id", pl.lit("timeout").alias("kind"), pl.col("a").alias("start"), (pl.col("b") - LEAD).alias("end")))
    return _keep(pl.concat(out).drop_nulls())
