"""Pregame player roles (QB1, RB1-2, WR1-3, TE1) for every team in every game.

A player's role in a game is his rank, within his position group on that week's roster, by his
usage earlier in the same season (games strictly before kickoff), ties and week 1 broken by his
previous-season usage: QB = pass attempts, RB = carries + targets, WR/TE = targets. Only information available before
kickoff is used: roster membership (statuses ACT/INA, i.e. not game-day inactives knowledge
beyond the roster itself) and past usage. Players outside the role slots get role NULL.

Output: data/processed/nfl_roles.parquet
  game_id, season, week, team, player_id, player_name, pos_group, cur_season_usage,
  prev_season_usage, rank, role
Run: python -m src.models.roles
"""
from __future__ import annotations

import polars as pl

from src.paths import PROCESSED, RAW

SLOTS = {"QB": 1, "RB": 2, "WR": 3, "TE": 1}


def _read(table: str) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(p) for p in sorted((RAW / "nflverse" / table).glob("*.parquet"))],
                     how="diagonal_relaxed")


def build_roles() -> pl.DataFrame:
    games = pl.read_parquet(PROCESSED / "nfl_games.parquet").select(
        "game_id", "season", "week", "game_type", "kickoff_utc", "home_team", "away_team")
    team_games = pl.concat([
        games.select("game_id", "season", "week", "kickoff_utc", pl.col("home_team").alias("team")),
        games.select("game_id", "season", "week", "kickoff_utc", pl.col("away_team").alias("team")),
    ])

    ps = _read("player_stats").filter(pl.col("position").is_in(list(SLOTS)))
    usage = ps.join(games.select("game_id", "kickoff_utc"), on="game_id", how="inner").with_columns(
        pl.when(pl.col("position") == "QB").then(pl.col("attempts"))
        .when(pl.col("position") == "RB").then(pl.col("carries") + pl.col("targets"))
        .otherwise(pl.col("targets")).fill_null(0).cast(pl.Float64).alias("usage")
    ).select("player_id", "season", "kickoff_utc", "usage").sort("player_id", "kickoff_utc")
    # running usage within the season, inclusive of each game (as-of joins take it strictly before)
    season_cum = usage.with_columns(
        pl.col("usage").cum_sum().over("player_id", "season").alias("cur_season_usage")
    ).select("player_id", "season", pl.col("kickoff_utc").alias("asof_time"), "cur_season_usage")
    prev_season = usage.group_by("player_id", "season").agg(pl.col("usage").sum().alias("prev_season_usage")
                                                           ).with_columns(pl.col("season") + 1)

    rosters = _read("rosters_weekly").filter(
        pl.col("status").is_in(["ACT", "INA"]), pl.col("position").is_in(list(SLOTS)),
    ).select("season", "week", "team", pl.col("gsis_id").alias("player_id"),
             pl.col("full_name").alias("player_name"), pl.col("position").alias("pos_group")
             ).unique(["season", "week", "team", "player_id"])
    cand = team_games.join(rosters, on=["season", "week", "team"], how="inner")
    # as-of: this season's usage from games strictly before this kickoff
    cand = cand.with_columns((pl.col("kickoff_utc") - pl.duration(minutes=1)).alias("cutoff")).sort("cutoff")
    cand = cand.join_asof(season_cum.sort("asof_time"), left_on="cutoff", right_on="asof_time",
                          by=["player_id", "season"], strategy="backward").join(
        prev_season, on=["player_id", "season"], how="left").with_columns(
        pl.col("cur_season_usage").fill_null(0.0), pl.col("prev_season_usage").fill_null(0.0))
    # rank by this season's usage so far, then last season's (decides week 1)
    cand = cand.sort("cur_season_usage", "prev_season_usage", "player_id",
                     descending=[True, True, False]).with_columns(
        pl.int_range(1, pl.len() + 1).over("game_id", "team", "pos_group").alias("rank"),
        (pl.col("cur_season_usage") + pl.col("prev_season_usage")).alias("usage_score"))
    slots = pl.col("pos_group").replace_strict(SLOTS, return_dtype=pl.Int64)
    roles = cand.with_columns(
        pl.when((pl.col("rank") <= slots) & (pl.col("usage_score") > 0))
        .then(pl.col("pos_group") + pl.col("rank").cast(pl.Utf8)).alias("role")
    ).select("game_id", "season", "week", "team", "player_id", "player_name", "pos_group",
             "cur_season_usage", "prev_season_usage", "rank", "role")
    roles.write_parquet(PROCESSED / "nfl_roles.parquet")
    return roles


if __name__ == "__main__":
    r = build_roles()
    print(f"nfl_roles: {r.height} roster-player-games, {r['role'].is_not_null().sum()} with a role")
