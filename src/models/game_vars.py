"""One row per game with every variable a combo leg can be a threshold on.

Game level (home perspective): margin, total, h1_margin, h1_total.
Side level (home_/away_): pts, h1_pts, tds, and for each pregame role (src/models/roles.py)
the player's stats in that game: QB1 pass_yds/pass_tds/completions/attempts/rush_yds/td;
RB1-2 rush_yds/rec_yds/receptions/td; WR1-3 and TE1 rec_yds/receptions/td.
`td` = rushing + receiving touchdowns (what "anytime touchdown" pays on). A role player with
no stat line in the game (did not play) gets NULL, as a prop on him would be voided.

Output: data/processed/nfl_game_vars.parquet
Run: python -m src.models.game_vars
"""
from __future__ import annotations

import polars as pl

from src.models.roles import _read
from src.paths import PROCESSED

ROLE_STATS = {
    "QB1": ["pass_yds", "pass_tds", "completions", "attempts", "rush_yds", "td"],
    **{r: ["rush_yds", "rec_yds", "receptions", "td"] for r in ("RB1", "RB2")},
    **{r: ["rec_yds", "receptions", "td"] for r in ("WR1", "WR2", "WR3", "TE1")},
}


def game_level() -> pl.DataFrame:
    g = pl.read_parquet(PROCESSED / "nfl_games.parquet").filter(pl.col("home_score").is_not_null())
    pbp = _read("pbp").select("game_id", "qtr", "total_home_score", "total_away_score",
                              "touchdown", "td_team", "posteam")
    half = (pbp.filter(pl.col("qtr") <= 2).group_by("game_id")
            .agg(pl.col("total_home_score").max().alias("home_h1_pts"),
                 pl.col("total_away_score").max().alias("away_h1_pts")))
    tds = (pbp.filter(pl.col("touchdown") == 1).drop_nulls("td_team")
           .group_by("game_id", "td_team").agg(pl.len().alias("tds")))
    out = (g.select("game_id", "season", "week", "home_team", "away_team",
                    pl.col("home_score").alias("home_pts"), pl.col("away_score").alias("away_pts"))
           .join(half, on="game_id", how="left")
           .join(tds.rename({"td_team": "home_team", "tds": "home_tds"}), on=["game_id", "home_team"], how="left")
           .join(tds.rename({"td_team": "away_team", "tds": "away_tds"}), on=["game_id", "away_team"], how="left")
           .with_columns(pl.col("home_tds").fill_null(0), pl.col("away_tds").fill_null(0)))
    return out.with_columns(
        (pl.col("home_pts") - pl.col("away_pts")).alias("margin"),
        (pl.col("home_pts") + pl.col("away_pts")).alias("total"),
        (pl.col("home_h1_pts") - pl.col("away_h1_pts")).alias("h1_margin"),
        (pl.col("home_h1_pts") + pl.col("away_h1_pts")).alias("h1_total"),
    )


def role_stats() -> pl.DataFrame:
    roles = pl.read_parquet(PROCESSED / "nfl_roles.parquet").drop_nulls("role")
    ps = _read("player_stats").select(
        "game_id", "player_id", pl.col("passing_yards").alias("pass_yds"),
        pl.col("passing_tds").alias("pass_tds"), "completions", "attempts",
        pl.col("rushing_yards").alias("rush_yds"), pl.col("receiving_yards").alias("rec_yds"),
        "receptions", (pl.col("rushing_tds").fill_null(0) + pl.col("receiving_tds").fill_null(0)).alias("td"))
    return roles.join(ps, on=["game_id", "player_id"], how="inner")  # inner: player recorded a stat line


def build() -> pl.DataFrame:
    g = game_level()
    rs = role_stats()
    wide = g
    for side in ("home", "away"):
        team_col = f"{side}_team"
        for role, stats in ROLE_STATS.items():
            part = rs.filter(pl.col("role") == role).select(
                "game_id", pl.col("team").alias(team_col),
                *[pl.col(s).cast(pl.Float64).alias(f"{side}_{role}_{s}") for s in stats])
            wide = wide.join(part, on=["game_id", team_col], how="left")
    wide.write_parquet(PROCESSED / "nfl_game_vars.parquet")
    return wide


def mirrored(gv: pl.DataFrame) -> pl.DataFrame:
    """Same games seen from the away side (swap home_/away_, negate margins): symmetric estimates."""
    ren = {c: ("away_" + c[5:] if c.startswith("home_") else "home_" + c[5:])
           for c in gv.columns if c.startswith(("home_", "away_"))}
    m = gv.rename(ren).with_columns(-pl.col("margin"), -pl.col("h1_margin"))
    return pl.concat([gv, m.select(gv.columns)])


if __name__ == "__main__":
    w = build()
    var_cols = [c for c in w.columns if c not in ("game_id", "season", "week", "home_team", "away_team")]
    print(f"nfl_game_vars: {w.height} games x {len(var_cols)} variables; "
          f"non-null share min {min(w[c].is_not_null().mean() for c in var_cols):.2f}")
