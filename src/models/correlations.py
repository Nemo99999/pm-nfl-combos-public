"""Empirical same-game correlations between common combo leg types (nflverse).

One observation = one team in one game (team perspective; each game gives two rows).
Player legs use the team's *pre-game* role player: QB1 / RB1 / WR1 = most pass attempts /
carries / targets (WR only) over the team's earlier games that season. Week-1 games and games
where that player did not record a stat line are dropped for that variable (a prop on a
player who does not play is voided on Polymarket).

Pairs are estimated for all teams and separately from the favorite's and the underdog's side
(closing spread), because a leg backs a specific team and correlations flip sign with it.

Per pair we report Pearson, Spearman, Kendall tau-b and the Gaussian-copula correlation
implied by Kendall's tau, rho = sin(pi * tau / 2) (exact for continuous margins; an
approximation for discrete / binary ones, flagged in `discrete`). For binary-binary pairs
we also report lift = P(A and B) / (P(A) P(B)).

Seasons: completed seasons only (default 2018-2025), so nothing from the 2026 season used
for evaluation leaks into these estimates.

Output: data/processed/leg_correlations.parquet, reports/leg_correlations.csv
Run: python -m src.models.correlations
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats

from src.paths import PROCESSED, RAW, ROOT

SEASONS = range(2018, 2026)

# variable -> (description, Polymarket sportsMarketType it proxies, discrete?)
VARIABLES = {
    "margin": ("team points - opp points", "moneyline/spreads", True),
    "win": ("team wins (ties dropped)", "moneyline", True),
    "cover": ("team covers closing spread (pushes dropped)", "spreads", True),
    "total": ("game total points", "totals", True),
    "over": ("total > closing total (pushes dropped)", "totals", True),
    "team_pts": ("team points", "team_totals", True),
    "qb_pass_yds": ("own QB1 passing yards", "passing_yards", False),
    "qb_pass_tds": ("own QB1 passing TDs", "passing_touchdowns", True),
    "rb_rush_yds": ("own RB1 rushing yards", "rushing_yards", False),
    "rb_td": ("own RB1 scores rush/rec TD", "anytime_touchdowns", True),
    "wr_rec_yds": ("own WR1 receiving yards", "receiving_yards", False),
    "wr_rec": ("own WR1 receptions", "receptions", True),
    "wr_td": ("own WR1 scores receiving TD", "anytime_touchdowns", True),
}
OPP_VARS = ["qb_pass_yds", "rb_rush_yds", "wr_rec_yds"]
PAIRS = [
    ("win", "cover"), ("win", "team_pts"), ("over", "team_pts"),
    ("win", "over"), ("cover", "over"), ("margin", "total"), ("team_pts", "opp_team_pts"),
    ("win", "qb_pass_yds"), ("win", "rb_rush_yds"), ("win", "wr_rec_yds"), ("win", "rb_td"),
    ("win", "wr_td"), ("win", "opp_qb_pass_yds"), ("margin", "qb_pass_yds"),
    ("margin", "rb_rush_yds"), ("margin", "wr_rec_yds"), ("margin", "opp_qb_pass_yds"),
    ("cover", "qb_pass_yds"), ("cover", "rb_rush_yds"),
    ("over", "qb_pass_yds"), ("over", "rb_rush_yds"), ("over", "wr_rec_yds"), ("over", "rb_td"),
    ("over", "wr_td"), ("over", "opp_qb_pass_yds"), ("total", "qb_pass_yds"),
    ("total", "rb_rush_yds"), ("total", "wr_rec_yds"),
    ("qb_pass_yds", "wr_rec_yds"), ("qb_pass_yds", "wr_rec"), ("qb_pass_tds", "wr_td"),
    ("qb_pass_yds", "rb_rush_yds"), ("qb_pass_yds", "opp_qb_pass_yds"),
    ("rb_rush_yds", "rb_td"), ("rb_rush_yds", "opp_rb_rush_yds"),
    ("wr_rec_yds", "opp_wr_rec_yds"), ("rb_td", "wr_td"),
]


def team_games(seasons=SEASONS) -> pl.DataFrame:
    g = pl.read_parquet(PROCESSED / "nfl_games.parquet").filter(
        pl.col("season").is_in(list(seasons)), pl.col("home_score").is_not_null())
    home = g.select(
        "game_id", "season", "week", pl.col("home_team").alias("team"),
        pl.col("away_team").alias("opp"), pl.col("home_score").alias("team_pts"),
        pl.col("away_score").alias("opp_team_pts"), "total", "total_line",
        pl.col("spread_line").alias("team_exp_margin"))
    away = g.select(
        "game_id", "season", "week", pl.col("away_team").alias("team"),
        pl.col("home_team").alias("opp"), pl.col("away_score").alias("team_pts"),
        pl.col("home_score").alias("opp_team_pts"), "total", "total_line",
        (-pl.col("spread_line")).alias("team_exp_margin"))
    # nflverse spread_line is the expected home margin, so the team covers iff margin > its line
    return pl.concat([home, away]).with_columns(
        (pl.col("team_pts") - pl.col("opp_team_pts")).alias("margin"),
    ).with_columns(
        pl.when(pl.col("margin") != 0).then((pl.col("margin") > 0).cast(pl.Int8)).alias("win"),
        pl.when(pl.col("margin") != pl.col("team_exp_margin"))
        .then((pl.col("margin") > pl.col("team_exp_margin")).cast(pl.Int8)).alias("cover"),
        pl.when(pl.col("total") != pl.col("total_line"))
        .then((pl.col("total") > pl.col("total_line")).cast(pl.Int8)).alias("over"),
    )


def role_players(ps: pl.DataFrame) -> pl.DataFrame:
    """Team's pre-game QB1/RB1/WR1 for each game, from earlier games that season."""
    roles = {"qb": ("QB", "attempts"), "rb": ("RB", "carries"), "wr": ("WR", "targets")}
    games = ps.select("season", "week", "game_id", "team").unique()
    out = games
    for role, (pos, usage) in roles.items():
        p = ps.filter(pl.col("position") == pos).select("season", "week", "team", "player_id", usage)
        # cumulative usage *before* each week: join all earlier weeks of the same season
        prior = (
            games.join(p, on=["season", "team"], suffix="_p")
            .filter(pl.col("week_p") < pl.col("week"))
            .group_by("game_id", "team", "player_id").agg(pl.col(usage).sum().alias("u"))
            .sort("u", "player_id", descending=[True, False])
            .group_by("game_id", "team").first()
            .select("game_id", "team", pl.col("player_id").alias(f"{role}1_id"))
        )
        out = out.join(prior, on=["game_id", "team"], how="left")
    return out


def team_game_table(seasons=SEASONS) -> pl.DataFrame:
    ps = pl.concat(
        [pl.read_parquet(RAW / "nflverse" / "player_stats" / f"{s}.parquet") for s in seasons],
        how="diagonal_relaxed")
    roles = role_players(ps)
    stat = ps.select("game_id", "player_id", "passing_yards", "passing_tds", "rushing_yards",
                     "rushing_tds", "receiving_yards", "receiving_tds", "receptions")
    t = team_games(seasons).join(roles.drop("season", "week"), on=["game_id", "team"], how="left")
    t = (
        t.join(stat.select("game_id", pl.col("player_id").alias("qb1_id"),
                           pl.col("passing_yards").alias("qb_pass_yds"),
                           pl.col("passing_tds").alias("qb_pass_tds")),
               on=["game_id", "qb1_id"], how="left")
        .join(stat.select("game_id", pl.col("player_id").alias("rb1_id"),
                          pl.col("rushing_yards").alias("rb_rush_yds"),
                          ((pl.col("rushing_tds") + pl.col("receiving_tds")) > 0).cast(pl.Int8)
                          .alias("rb_td")),
              on=["game_id", "rb1_id"], how="left")
        .join(stat.select("game_id", pl.col("player_id").alias("wr1_id"),
                          pl.col("receiving_yards").alias("wr_rec_yds"),
                          pl.col("receptions").alias("wr_rec"),
                          (pl.col("receiving_tds") > 0).cast(pl.Int8).alias("wr_td")),
              on=["game_id", "wr1_id"], how="left")
    )
    opp = t.select("game_id", pl.col("team").alias("opp"),
                   *[pl.col(v).alias(f"opp_{v}") for v in OPP_VARS])
    return t.join(opp, on=["game_id", "opp"], how="left")


def pair_stats(t: pl.DataFrame, a: str, b: str) -> dict:
    d = t.select("season", a, b).drop_nulls()
    x, y = d[a].to_numpy().astype(float), d[b].to_numpy().astype(float)
    tau = stats.kendalltau(x, y).statistic
    by_season = [stats.kendalltau(s[a].to_numpy(), s[b].to_numpy()).statistic
                 for _, s in d.group_by("season") if s.height > 30]
    base = lambda v: v.removeprefix("opp_")
    row = {
        "var_a": a, "var_b": b, "n": d.height,
        "pearson": float(np.corrcoef(x, y)[0, 1]),
        "spearman": float(stats.spearmanr(x, y).statistic),
        "kendall_tau": float(tau),
        "copula_rho": math.sin(math.pi * tau / 2),
        "kendall_tau_season_sd": float(np.std(by_season, ddof=1)) if len(by_season) > 1 else None,
        "discrete": VARIABLES[base(a)][2] or VARIABLES[base(b)][2],
        "lift": None,
    }
    if set(np.unique(x)) <= {0, 1} and set(np.unique(y)) <= {0, 1}:
        row["lift"] = float(np.mean(x * y) / (np.mean(x) * np.mean(y)))
    return row


# pairs whose "all teams" correlation is zero by construction: each game enters once per team
# with margin mirrored and total unchanged, so only a perspective (favorite/underdog) is informative
SYMMETRIC = {("win", "over"), ("cover", "over"), ("margin", "total"), ("team_pts", "opp_team_pts")}
PERSPECTIVES = {
    "all": pl.lit(True),
    "favorite": pl.col("team_exp_margin") > 0,  # closing line favours this team
    "underdog": pl.col("team_exp_margin") < 0,
}


def main() -> None:
    t = team_game_table()
    t.write_parquet(PROCESSED / "nfl_team_games.parquet")
    rows = []
    for persp, cond in PERSPECTIVES.items():
        sub = t.filter(cond)
        for a, b in PAIRS:
            if persp == "all" and (a, b) in SYMMETRIC:
                continue
            rows.append({"perspective": persp, **pair_stats(sub, a, b)})
    out = pl.DataFrame(rows)
    out.write_parquet(PROCESSED / "leg_correlations.parquet")
    (ROOT / "reports").mkdir(exist_ok=True)
    out.write_csv(ROOT / "reports" / "leg_correlations.csv")
    cover = {v: t[v].is_not_null().mean() for v in ["qb_pass_yds", "rb_rush_yds", "wr_rec_yds"]}
    print(f"team-games={t.height} seasons={min(SEASONS)}-{max(SEASONS)} player coverage={cover}")
    with pl.Config(tbl_rows=60, float_precision=3, tbl_width_chars=160):
        print(out.drop("discrete"))


if __name__ == "__main__":
    main()
