"""Player-game table for prop models: candidates, pregame features, labels.

Candidates: for every team-game (2016-), each QB/RB/WR/TE on that week's roster (statuses
ACT/INA/DEV, i.e. not on reserve, cut or suspended; membership only, the game-day status is not
used) who played offensive snaps in the current or previous season before kickoff. A candidate
that records no offensive snap in the game is a did-not-play row (`played` = 0).

Features (all from earlier games or pregame reports):
- per stat: EWMA over the player's earlier played games (half-life HALF_LIFE), shrunk toward the
  position mean of earlier seasons with weight SHRINK games (`<stat>_shr`); played-games count;
  season-to-date mean and last-season mean (benchmarks);
- role: offensive snap share EWMA, target and carry shares of team totals, depth-chart rank at
  his position (weekly chart before 2025, dated snapshot >= 24 h before kickoff from 2025);
- availability: this week's injury report status and practice status, days since his last
  played game, whether he played the team's previous game; teammates' target / carry share
  listed Out/Doubtful this week;
- opponent: EWMA of the stat allowed to his position group by the opponent, earlier games only;
- game context from `game_features` (team perspective): Elo edge, expected QB rating, team and
  opponent points EWMA, home/neutral/indoor.
Labels: played, and each stat in STATS (0 when he played but recorded none), anytime_td.
Output: data/processed/player_features.parquet
Run: python -m src.features.player_features
"""
from __future__ import annotations

from datetime import timedelta

import polars as pl

from src.features.team_features import DEPTH_LEAD, FRANCHISE, _read, team
from src.paths import PROCESSED, RAW

FIRST = 2016
POSITIONS = ["QB", "RB", "WR", "TE"]
STATS = ["targets", "receptions", "receiving_yards", "receiving_tds", "carries", "rushing_yards",
         "rushing_tds", "attempts", "completions", "passing_yards", "passing_tds"]
HALF_LIFE = 4
SHRINK = 3.0
KEEP_STATUS = ["ACT", "INA", "DEV"]


def _games() -> pl.DataFrame:
    return pl.read_parquet(PROCESSED / "game_features.parquet").select(
        "game_id", "season", "week", "game_type", "kickoff_utc", "home_team", "away_team")


def played_games(games: pl.DataFrame) -> pl.DataFrame:
    """One row per (player, game) with offensive snaps: stats (0 if none recorded), snap share."""
    players = pl.read_parquet(RAW / "nflverse" / "players.parquet",
                              columns=["gsis_id", "pfr_id", "position"]).drop_nulls("pfr_id")
    snaps = (_read("snap_counts", seasons=range(FIRST - 1, 2100))
             .filter(pl.col("offense_snaps") > 0)
             .join(players.select("gsis_id", "pfr_id"), left_on="pfr_player_id", right_on="pfr_id")
             .select("game_id", "gsis_id", team("team"), "offense_pct",
                     pl.col("position").replace({"FB": "RB"}).alias("pos")))
    ps = (_read("player_stats", seasons=range(FIRST - 1, 2100))
          .select("game_id", pl.col("player_id").alias("gsis_id"), *STATS))
    ko = _read("schedules", seasons=range(FIRST - 1, 2100)).select(
        "game_id", "season", "week",
        (pl.col("gameday") + " " + pl.col("gametime")).str.to_datetime("%Y-%m-%d %H:%M")
        .dt.replace_time_zone("America/New_York").dt.convert_time_zone("UTC").alias("kickoff_utc"))
    out = (snaps.filter(pl.col("pos").is_in(POSITIONS))
           .join(ps, on=["game_id", "gsis_id"], how="left")
           .with_columns([pl.col(c).fill_null(0).cast(pl.Float64) for c in STATS])
           .join(ko, on="game_id"))
    return out.with_columns(
        (pl.col("receiving_tds") + pl.col("rushing_tds")).alias("tds")).unique(["game_id", "gsis_id"])


def history(pg: pl.DataFrame) -> pl.DataFrame:
    """Per played game, the player's history INCLUDING that game (joined strictly before later)."""
    alpha = 1 - 0.5 ** (1 / HALF_LIFE)
    cols = STATS + ["tds", "offense_pct"]
    h = pg.sort("gsis_id", "kickoff_utc").with_columns(
        [pl.col(c).ewm_mean(alpha=alpha).over("gsis_id").alias(f"{c}_ewm") for c in cols]
        + [pl.int_range(1, pl.len() + 1).over("gsis_id").alias("n_played"),
           pl.int_range(1, pl.len() + 1).over("gsis_id", "season").alias("n_season")]
        + [(pl.col(c).cum_sum().over("gsis_id", "season")).alias(f"_{c}_cs") for c in STATS + ["tds"]])
    h = h.with_columns([(pl.col(f"_{c}_cs") / pl.col("n_season")).alias(f"{c}_std") for c in STATS + ["tds"]]
                       ).drop([f"_{c}_cs" for c in STATS + ["tds"]])
    last_season = (pg.group_by("gsis_id", "season").agg([pl.col(c).mean().alias(f"{c}_lastseason")
                                                         for c in STATS + ["tds"]])
                   .with_columns((pl.col("season") + 1).alias("season")))
    return h, last_season


def position_priors(pg: pl.DataFrame) -> pl.DataFrame:
    """Per (season, pos): mean of each stat over all earlier seasons (no current-season data)."""
    seasons = sorted(pg["season"].unique().to_list())
    rows = []
    for s in seasons[1:] + [seasons[-1] + 1]:
        prior = pg.filter(pl.col("season") < s).group_by("pos").agg(
            [pl.col(c).mean().alias(f"{c}_prior") for c in STATS + ["tds", "offense_pct"]])
        rows.append(prior.with_columns(pl.lit(s).alias("season")))
    return pl.concat(rows)


def candidates(games: pl.DataFrame, pg: pl.DataFrame) -> pl.DataFrame:
    ros = (_read("rosters_weekly", seasons=range(FIRST, 2100))
           .filter(pl.col("status").is_in(KEEP_STATUS))
           .select("season", "week", pl.col("game_type").replace({"WC": "POST", "DIV": "POST", "CON": "POST", "SB": "POST"}),
                   team("team"), "gsis_id").drop_nulls("gsis_id").unique())
    tg = pl.concat([games.select("game_id", "season", "week", "kickoff_utc",
                                 pl.col("game_type").replace({"WC": "POST", "DIV": "POST", "CON": "POST", "SB": "POST"}),
                                 pl.col(s).alias("team"), pl.col(o).alias("opp"),
                                 pl.lit(1.0 if s == "home_team" else -1.0).alias("side"))
                    for s, o in (("home_team", "away_team"), ("away_team", "home_team"))])
    c = tg.join(ros, on=["season", "week", "game_type", "team"])
    # last played game strictly before kickoff, current or previous season
    last = pg.select("gsis_id", pl.col("kickoff_utc").alias("last_played"), pl.col("season").alias("last_season"),
                     "pos", pl.col("team").alias("last_team")).sort("last_played")
    c = c.sort("kickoff_utc").join_asof(last, left_on="kickoff_utc", right_on="last_played", by="gsis_id",
                                        strategy="backward", allow_exact_matches=False)
    c = c.filter(pl.col("last_played").is_not_null(), pl.col("last_season") >= pl.col("season") - 1)
    played = pg.select("game_id", "gsis_id", pl.lit(1).alias("played"), *STATS, "tds")
    c = c.join(played, on=["game_id", "gsis_id"], how="left").with_columns(
        pl.col("played").fill_null(0), *[pl.col(x).fill_null(0.0) for x in STATS + ["tds"]])
    return c


def opponent_allowed(pg: pl.DataFrame, games: pl.DataFrame) -> pl.DataFrame:
    """Per (game, defense team, pos): EWMA over the defense's earlier games of stats allowed."""
    alpha = 1 - 0.5 ** (1 / 8)
    tg = pl.concat([games.select("game_id", pl.col(s).alias("team"), pl.col(o).alias("defense"))
                    for s, o in (("home_team", "away_team"), ("away_team", "home_team"))])
    allowed = (pg.join(tg, on=["game_id", "team"])
               .group_by("game_id", "kickoff_utc", "defense", "pos").agg([pl.col(c).sum() for c in STATS + ["tds"]])
               .sort("defense", "pos", "kickoff_utc")
               .with_columns([pl.col(c).shift(1).ewm_mean(alpha=alpha, ignore_nulls=True).over("defense", "pos")
                              .alias(f"opp_{c}_allowed") for c in STATS + ["tds"]]))
    return allowed.select("game_id", "defense", "pos", *[f"opp_{c}_allowed" for c in STATS + ["tds"]])


def depth_rank(c: pl.DataFrame) -> pl.DataFrame:
    wk = (_read("depth_charts", seasons=range(FIRST, 2025))
          .filter(pl.col("formation") == "Offense", pl.col("position").replace({"FB": "RB"}).is_in(POSITIONS))
          .group_by("season", "week", "game_type", team("club_code").alias("team"), "gsis_id")
          .agg(pl.col("depth_team").cast(pl.Int32).min().alias("depth_rank")))
    dated = (_read("depth_charts", seasons=range(2025, 2100))
             .filter(pl.col("pos_abb").replace({"FB": "RB"}).is_in(POSITIONS))
             .select(pl.col("dt").str.to_datetime("%Y-%m-%dT%H:%M:%SZ", time_zone="UTC"), team("team"),
                     "gsis_id", pl.col("pos_rank").cast(pl.Int32))
             .group_by("dt", "team", "gsis_id").agg(pl.col("pos_rank").min().alias("depth_rank")).sort("dt"))
    old = c.filter(pl.col("season") < 2025).join(wk, on=["season", "week", "game_type", "team", "gsis_id"], how="left")
    new = (c.filter(pl.col("season") >= 2025).with_columns((pl.col("kickoff_utc") - DEPTH_LEAD).alias("_cut"))
           .sort("_cut").join_asof(dated.select("dt", "team", "gsis_id", "depth_rank").sort("dt"), left_on="_cut",
                                   right_on="dt", by=["team", "gsis_id"], strategy="backward")
           .drop("_cut", "dt"))
    # a dated snapshot older than the season start is stale
    return pl.concat([old, new], how="diagonal_relaxed").with_columns(pl.col("depth_rank").fill_null(9))


def build() -> pl.DataFrame:
    games = _games()
    pg = played_games(games)
    hist, last_season = history(pg)
    c = candidates(games, pg)
    feat_cols = [f"{x}_ewm" for x in STATS + ["tds", "offense_pct"]] + ["n_played"] + \
        [f"{x}_std" for x in STATS + ["tds"]] + ["n_season"]
    h = hist.select("gsis_id", pl.col("kickoff_utc").alias("_hk"), pl.col("season").alias("_hs"), *feat_cols).sort("_hk")
    c = c.sort("kickoff_utc").join_asof(h, left_on="kickoff_utc", right_on="_hk", by="gsis_id",
                                        strategy="backward", allow_exact_matches=False)
    # season-to-date values only count if the earlier game was in this season
    c = c.with_columns([pl.when(pl.col("_hs") == pl.col("season")).then(pl.col(x)).otherwise(None).alias(x)
                        for x in [f"{s}_std" for s in STATS + ["tds"]]]
                       + [pl.when(pl.col("_hs") == pl.col("season")).then(pl.col("n_season")).otherwise(0).alias("n_season")]
                       ).drop("_hk", "_hs")
    c = c.join(last_season, on=["gsis_id", "season"], how="left")
    # shrinkage toward the position prior of earlier seasons
    c = c.join(position_priors(pg), on=["season", "pos"], how="left")
    w = 1 - 0.5 ** (pl.col("n_played").cast(pl.Float64) / HALF_LIFE)   # effective weight of history
    c = c.with_columns([((w * pl.col(f"{x}_ewm") * 1 / (1 - 0.5 ** (1 / HALF_LIFE)) + SHRINK * pl.col(f"{x}_prior"))
                         / (w * 1 / (1 - 0.5 ** (1 / HALF_LIFE)) + SHRINK)).alias(f"{x}_shr")
                        for x in STATS + ["tds", "offense_pct"]])
    # shares of team usage (shrunk values)
    c = c.with_columns(
        (pl.col("targets_shr") / pl.col("targets_shr").sum().over("game_id", "team")).alias("target_share"),
        (pl.col("carries_shr") / pl.col("carries_shr").sum().over("game_id", "team")).alias("carry_share"))
    # availability
    inj = (_read("injuries", seasons=range(FIRST, 2100))
           .select(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), team("team"), "gsis_id",
                   pl.col("report_status").alias("inj_status"), pl.col("practice_status"))
           .unique(["season", "week", "team", "gsis_id"]))
    c = c.join(inj, on=["season", "week", "team", "gsis_id"], how="left").with_columns(
        pl.col("inj_status").fill_null("None"), pl.col("practice_status").fill_null("None"),
        ((pl.col("kickoff_utc") - pl.col("last_played")).dt.total_hours() / 24).alias("days_since_played"))
    prev_team_game = (pl.concat([games.select("game_id", "kickoff_utc", pl.col(s).alias("team")) for s in ("home_team", "away_team")])
                      .sort("team", "kickoff_utc").with_columns(pl.col("kickoff_utc").shift(1).over("team").alias("prev_team_ko")))
    c = c.join(prev_team_game.select("game_id", "team", "prev_team_ko"), on=["game_id", "team"], how="left").with_columns(
        (pl.col("last_played") == pl.col("prev_team_ko")).fill_null(False).cast(pl.Float64).alias("played_last_team_game"))
    out_flag = pl.col("inj_status").is_in(["Out", "Doubtful"])
    c = c.with_columns(
        ((out_flag * pl.col("target_share")).sum().over("game_id", "team") - out_flag * pl.col("target_share")).alias("teammates_out_target_share"),
        ((out_flag * pl.col("carry_share")).sum().over("game_id", "team") - out_flag * pl.col("carry_share")).alias("teammates_out_carry_share"))
    c = depth_rank(c)
    c = c.join(opponent_allowed(pg, games), left_on=["game_id", "opp", "pos"], right_on=["game_id", "defense", "pos"], how="left")
    # game context, team perspective
    gf = pl.read_parquet(PROCESSED / "game_features.parquet")
    ctx = pl.concat([gf.select("game_id", pl.col(f"{s}_team").alias("team"),
                               (sign * pl.col("elo_edge")).alias("ctx_elo_edge"),
                               pl.col(f"{s}_qb_rating").alias("ctx_qb_rating"),
                               pl.col(f"{s}_points_ewm").alias("ctx_points_ewm"),
                               pl.col(f"{o}_points_allowed_ewm").alias("ctx_opp_points_allowed_ewm"),
                               pl.col(f"{s}_plays_ewm").alias("ctx_plays_ewm"),
                               pl.col("indoor").alias("ctx_indoor"))
                     for s, o, sign in (("home", "away", 1.0), ("away", "home", -1.0))])
    c = c.join(ctx, on=["game_id", "team"], how="left")
    return c.with_columns((pl.col("tds") >= 1).cast(pl.Float64).alias("anytime_td"))


def run() -> None:
    df = build()
    df.write_parquet(PROCESSED / "player_features.parquet")
    print(f"player_features: {df.height:,} candidate player-games, {df['played'].mean():.1%} played, "
          f"seasons {df['season'].min()}-{df['season'].max()}, {len(df.columns)} columns")
    print(df.group_by("pos").agg(pl.len(), pl.col("played").mean()).sort("pos"))


if __name__ == "__main__":
    run()
