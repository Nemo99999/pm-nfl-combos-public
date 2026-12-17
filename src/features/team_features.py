"""Pregame game table: one row per game, features from information available before kickoff.

Feature groups (home_*, away_* and diff_*):
- Elo (schedules 2000-), K=20, margin-of-victory multiplier, home field 48 (0 at neutral
  sites), regressed 1/3 toward 1505 between seasons.
- Team efficiency from play-by-play (2015-): EPA/play and success rate on offense and defense
  (pass and run separately), plays run/faced and points scored/allowed, exponentially weighted over the team's earlier games (half-life
  HALF_LIFE games, across seasons) plus season-to-date means.
- Expected starting QB: first of depth-chart QB1, previous game's starter, depth-chart QB2 not
  listed Out/Doubtful that week (weekly chart before 2025; the latest dated snapshot at least
  24 h before kickoff from 2025). Rating = his EPA per dropback over earlier games, game-weighted with half-life
  QB_HALF_LIFE games and shrunk toward QB_PRIOR with QB_PRIOR_N dropbacks.
- Rest days (schedules), neutral site, division game, roof.
- Injuries: summed snap share (EWMA over earlier games) of players reported Out/Doubtful,
  and separately Questionable, on the week's injury report, offense and defense.
Labels: home_win (1, 0, 0.5 for ties), margin (home - away), total.
Benchmarks (never features): closing spread/total and de-vigged moneyline from nflverse
schedules (`bench_*`).

Every feature is computed by `build(inputs)` from inputs that a leakage test can truncate at
a kickoff (`tests/test_feature_leakage.py`).
Output: data/processed/game_features.parquet
Run: python -m src.features.team_features
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta

import polars as pl

from src.paths import PROCESSED, RAW

FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA", "JAC": "JAX"}
ELO_K, ELO_HFA, ELO_MEAN, ELO_REVERT = 20.0, 48.0, 1505.0, 1 / 3
HALF_LIFE = 8          # team efficiency EWMA, games
QB_HALF_LIFE = 16      # QB rating, games
QB_PRIOR, QB_PRIOR_N = -0.10, 150.0   # EPA/dropback of an unproven QB, weight in dropbacks
DEPTH_LEAD = timedelta(hours=24)      # dated depth-chart snapshots must be this old at kickoff
PBP_FROM = 2015
INJ_STATUSES = {"out": ["Out", "Doubtful"], "q": ["Questionable"]}

EFF_COLS = ["epa", "pass_epa", "rush_epa", "success", "plays", "points"]


def team(col: str) -> pl.Expr:
    return pl.col(col).replace(FRANCHISE)


@dataclass
class Inputs:
    sched: pl.DataFrame      # all seasons, kickoff_utc, teams normalised
    pbp: pl.DataFrame        # plays (subset of columns), teams normalised
    depth_weekly: pl.DataFrame
    depth_dated: pl.DataFrame
    injuries: pl.DataFrame
    snaps: pl.DataFrame      # with gsis_id


def _read(name: str, seasons=None, columns=None) -> pl.DataFrame:
    files = sorted((RAW / "nflverse" / name).glob("*.parquet"))
    if seasons is not None:
        files = [f for f in files if int(f.stem) in seasons]
    return pl.concat([pl.read_parquet(f, columns=columns) for f in files], how="diagonal_relaxed")


def load_inputs() -> Inputs:
    sched = _read("schedules").with_columns(
        (pl.col("gameday") + " " + pl.col("gametime")).str.to_datetime("%Y-%m-%d %H:%M")
        .dt.replace_time_zone("America/New_York").dt.convert_time_zone("UTC").alias("kickoff_utc"),
        team("home_team"), team("away_team"))
    pbp_cols = ["game_id", "season", "week", "posteam", "defteam", "play_type", "epa", "success",
                "qb_dropback", "qb_epa", "passer_player_id", "rusher_player_id"]
    pbp = (_read("pbp", columns=pbp_cols)
           .filter(pl.col("season") >= PBP_FROM)
           .with_columns(team("posteam"), team("defteam")))
    depth_weekly = (_read("depth_charts", seasons=range(PBP_FROM, 2025))
                    .filter(pl.col("position") == "QB", pl.col("depth_team").is_in(["1", "2"]),
                            pl.col("formation") == "Offense")
                    .select("season", "week", "game_type", team("club_code").alias("team"), "gsis_id",
                            pl.col("depth_team").cast(pl.Int32).alias("rank")))
    depth_dated = (_read("depth_charts", seasons=range(2025, 2100))
                   .filter(pl.col("pos_abb") == "QB", pl.col("pos_rank").is_in([1, 2]))
                   .select(pl.col("dt").str.to_datetime("%Y-%m-%dT%H:%M:%SZ", time_zone="UTC"),
                           team("team"), "gsis_id", pl.col("pos_rank").cast(pl.Int32).alias("rank")))
    injuries = (_read("injuries", seasons=range(PBP_FROM, 2100))
                .select(pl.col("season").cast(pl.Int32), "game_type", pl.col("week").cast(pl.Int32),
                        team("team"), "gsis_id", "report_status"))
    players = pl.read_parquet(RAW / "nflverse" / "players.parquet", columns=["gsis_id", "pfr_id"])
    snaps = (_read("snap_counts", seasons=range(PBP_FROM, 2100))
             .join(players.drop_nulls(), left_on="pfr_player_id", right_on="pfr_id", how="left")
             .select("game_id", "season", "week", team("team"), "gsis_id", "offense_pct", "defense_pct"))
    return Inputs(sched, pbp, depth_weekly, depth_dated, injuries, snaps)


# ---------------------------------------------------------------- Elo
def elo(sched: pl.DataFrame) -> pl.DataFrame:
    """Pregame Elo of both teams for every game (games without a result are not used to update)."""
    rating: dict[str, float] = {}
    season_of: dict[str, int] = {}
    rows = []
    for g in sched.sort("kickoff_utc", "game_id").iter_rows(named=True):
        for t in (g["home_team"], g["away_team"]):
            if t not in rating:
                rating[t] = ELO_MEAN
            elif season_of[t] != g["season"]:
                rating[t] += ELO_REVERT * (ELO_MEAN - rating[t])
            season_of[t] = g["season"]
        h, a = rating[g["home_team"]], rating[g["away_team"]]
        hfa = 0.0 if g["location"] == "Neutral" else ELO_HFA
        rows.append({"game_id": g["game_id"], "home_elo": h, "away_elo": a, "elo_hfa": hfa})
        if g["result"] is None:
            continue
        diff = h + hfa - a
        exp_home = 1 / (1 + 10 ** (-diff / 400))
        score = 1.0 if g["result"] > 0 else 0.0 if g["result"] < 0 else 0.5
        mov = abs(g["result"])
        winner_diff = diff if g["result"] > 0 else -diff
        mult = math.log(mov + 1) * 2.2 / (winner_diff * 0.001 + 2.2) if mov else 1.0
        delta = ELO_K * mult * (score - exp_home)
        rating[g["home_team"]] += delta
        rating[g["away_team"]] -= delta
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- team efficiency
def team_games(pbp: pl.DataFrame, sched: pl.DataFrame) -> pl.DataFrame:
    """Per team and game: offensive and defensive efficiency (that game only)."""
    plays = pbp.filter(pl.col("play_type").is_in(["pass", "run"]), pl.col("epa").is_not_null())
    agg = [pl.col("epa").mean().alias("epa"),
           pl.col("epa").filter(pl.col("play_type") == "pass").mean().alias("pass_epa"),
           pl.col("epa").filter(pl.col("play_type") == "run").mean().alias("rush_epa"),
           pl.col("success").mean().alias("success"),
           pl.len().cast(pl.Float64).alias("plays")]
    off = plays.group_by("game_id", pl.col("posteam").alias("team")).agg(agg)
    dfn = plays.group_by("game_id", pl.col("defteam").alias("team")).agg(agg)
    tg = off.join(dfn, on=["game_id", "team"], suffix="_allowed")
    ko = pl.concat([sched.select("game_id", "season", "kickoff_utc", pl.col(f"{s}_team").alias("team"),
                                 pl.col(f"{s}_score").cast(pl.Float64).alias("points"),
                                 pl.col(f"{o}_score").cast(pl.Float64).alias("points_allowed"))
                    for s, o in (("home", "away"), ("away", "home"))])
    return tg.join(ko, on=["game_id", "team"]).sort("team", "kickoff_utc")


def _ewm_prior(df: pl.DataFrame, cols: list[str], half_life: float, by: str) -> pl.DataFrame:
    """EWMA over each group's earlier rows only (shifted by one), plus season-to-date means."""
    alpha = 1 - 0.5 ** (1 / half_life)
    out = df.sort(by, "kickoff_utc").with_columns(
        [pl.col(c).shift(1).ewm_mean(alpha=alpha, ignore_nulls=True).over(by).alias(f"{c}_ewm")
         for c in cols]
        + [pl.col(c).shift(1).cum_sum().over(by, "season").alias(f"_{c}_cs") for c in cols]
        + [pl.col(c).shift(1).cum_count().over(by, "season").alias(f"_{c}_n") for c in cols])
    # rows after an unplayed game (null input) keep the last available value
    out = out.with_columns([pl.col(f"{c}_ewm").forward_fill().over(by) for c in cols]
                           + [pl.col(f"_{c}_cs").forward_fill().over(by, "season") for c in cols])
    return out.with_columns([(pl.col(f"_{c}_cs") / pl.col(f"_{c}_n")).alias(f"{c}_std") for c in cols]
                            + [pl.col(f"_{cols[0]}_n").alias("games_this_season")]
                            ).drop([f"_{c}_cs" for c in cols] + [f"_{c}_n" for c in cols])


def efficiency(pbp: pl.DataFrame, sched: pl.DataFrame) -> pl.DataFrame:
    """Pregame efficiency features per (game_id, team), from the team's earlier games."""
    tg = team_games(pbp, sched)
    cols = EFF_COLS + [f"{c}_allowed" for c in EFF_COLS]
    upcoming = (pl.concat([sched.select("game_id", "season", "kickoff_utc", pl.col(s).alias("team"))
                           for s in ("home_team", "away_team")])
                .filter(pl.col("season") >= PBP_FROM))
    # every scheduled game gets a row; played games carry their own values for later games
    rows = upcoming.join(tg.drop("season", "kickoff_utc"), on=["game_id", "team"], how="left")
    feats = _ewm_prior(rows, cols, HALF_LIFE, "team")
    keep = [f"{c}_ewm" for c in cols] + [f"{c}_std" for c in cols] + ["games_this_season"]
    return feats.select("game_id", "team", *keep)


# ---------------------------------------------------------------- QB
def qb_games(pbp: pl.DataFrame, sched: pl.DataFrame) -> pl.DataFrame:
    """Per QB and game: dropbacks and summed EPA (qb_epa), plus the team's starter (most dropbacks)."""
    db = (pbp.filter(pl.col("qb_dropback") == 1, pl.col("qb_epa").is_not_null())
          .with_columns(pl.coalesce("passer_player_id", "rusher_player_id").alias("qb"))
          .drop_nulls("qb")
          .group_by("game_id", pl.col("posteam").alias("team"), "qb")
          .agg(pl.len().alias("dropbacks"), pl.col("qb_epa").sum().alias("epa_sum")))
    ko = sched.select("game_id", "season", "kickoff_utc")
    return db.join(ko, on="game_id")


def qb_rating_before(qg: pl.DataFrame, qb: str, kickoff) -> tuple[float, float]:
    """Shrunk, game-weighted EPA/dropback of `qb` over games before `kickoff`; dropbacks seen."""
    hist = qg.filter(pl.col("qb") == qb, pl.col("kickoff_utc") < kickoff).sort("kickoff_utc")
    if hist.height == 0:
        return QB_PRIOR, 0.0
    w = [0.5 ** ((hist.height - 1 - i) / QB_HALF_LIFE) for i in range(hist.height)]
    n = sum(wi * d for wi, d in zip(w, hist["dropbacks"].to_list()))
    s = sum(wi * e for wi, e in zip(w, hist["epa_sum"].to_list()))
    return (s + QB_PRIOR * QB_PRIOR_N) / (n + QB_PRIOR_N), float(hist["dropbacks"].sum())


def expected_qb(inp: Inputs, games: pl.DataFrame, qg: pl.DataFrame) -> pl.DataFrame:
    """Expected starting QB per (game_id, team) and his pregame rating.

    Candidates in order: depth-chart QB1, the previous game's starter, depth-chart QB2; the first
    not listed Out/Doubtful on the week's injury report is chosen (QB1 if all are listed). On
    2016-2026 this picks the actual starter more often than either source alone.
    """
    starters = (qg.sort("dropbacks", descending=True).group_by("game_id", "team").first()
                .select("game_id", "team", pl.col("qb").alias("starter"), "kickoff_utc"))
    out_list = inp.injuries.filter(pl.col("report_status").is_in(INJ_STATUSES["out"]))
    rows = []
    for g in games.iter_rows(named=True):
        out_ids = set(out_list.filter(pl.col("season") == g["season"], pl.col("week") == g["week"],
                                      pl.col("game_type") == g["game_type"])["gsis_id"].to_list())
        for side in ("home", "away"):
            t = g[f"{side}_team"]
            ko = g["kickoff_utc"]
            prev = starters.filter(pl.col("team") == t, pl.col("kickoff_utc") < ko).sort("kickoff_utc")
            prev_qb = prev["starter"][-1] if prev.height else None
            if g["season"] >= 2025:
                d = inp.depth_dated.filter(pl.col("team") == t, pl.col("dt") <= ko - DEPTH_LEAD)
                d = d.filter(pl.col("dt") == d["dt"].max()) if d.height else d
            else:
                d = inp.depth_weekly.filter(pl.col("season") == g["season"], pl.col("week") == g["week"],
                                            pl.col("game_type") == g["game_type"], pl.col("team") == t)
            ranked = d.sort("rank")
            qb1 = ranked.filter(pl.col("rank") == 1)["gsis_id"].first() if d.height else None
            qb2 = ranked.filter(pl.col("rank") == 2)["gsis_id"].first() if d.height else None
            cands = [(qb1, "depth_qb1"), (prev_qb, "previous_starter"), (qb2, "depth_qb2")]
            avail = [c for c in cands if c[0] and c[0] not in out_ids]
            qb, src = (avail or [c for c in cands if c[0]] or [(None, "none")])[0]
            rating, seen = qb_rating_before(qg, qb, ko) if qb else (QB_PRIOR, 0.0)
            rows.append({"game_id": g["game_id"], "team": t, "qb_id": qb, "qb_source": src,
                         "qb_rating": rating, "qb_dropbacks_before": seen,
                         "qb_changed": float(qb is not None and prev_qb is not None and qb != prev_qb)})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- injuries
def injury_load(inp: Inputs, games: pl.DataFrame) -> pl.DataFrame:
    """Snap share (EWMA over earlier games) of players listed Out/Doubtful or Questionable."""
    alpha = 1 - 0.5 ** (1 / HALF_LIFE)
    ko = pl.concat([games.select("game_id", "kickoff_utc", pl.col(s).alias("team"))
                    for s in ("home_team", "away_team")])
    sn = (inp.snaps.drop_nulls("gsis_id").join(ko, on=["game_id", "team"])
          .sort("gsis_id", "kickoff_utc")
          .with_columns([pl.col(c).ewm_mean(alpha=alpha).over("gsis_id").alias(f"{c}_ewm")
                         for c in ("offense_pct", "defense_pct")]))
    rows = []
    for g in games.iter_rows(named=True):
        rep = inp.injuries.filter(pl.col("season") == g["season"], pl.col("week") == g["week"],
                                  pl.col("game_type") == g["game_type"])
        for side in ("home", "away"):
            t = g[f"{side}_team"]
            r = {"game_id": g["game_id"], "team": t}
            for key, statuses in INJ_STATUSES.items():
                ids = rep.filter(pl.col("team") == t, pl.col("report_status").is_in(statuses))["gsis_id"]
                last = (sn.filter(pl.col("gsis_id").is_in(ids.implode()), pl.col("kickoff_utc") < g["kickoff_utc"])
                        .group_by("gsis_id").agg(pl.col("offense_pct_ewm").last(), pl.col("defense_pct_ewm").last()))
                r[f"inj_{key}_off"] = float(last["offense_pct_ewm"].fill_null(0).sum())
                r[f"inj_{key}_def"] = float(last["defense_pct_ewm"].fill_null(0).sum())
            rows.append(r)
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- assembly
def _devig(home_ml, away_ml) -> pl.Expr:
    def imp(c):
        return pl.when(pl.col(c) < 0).then(-pl.col(c) / (-pl.col(c) + 100)).otherwise(100 / (pl.col(c) + 100))
    return imp(home_ml) / (imp(home_ml) + imp(away_ml))


def build(inp: Inputs, seasons: range) -> pl.DataFrame:
    sched = inp.sched
    games = sched.filter(pl.col("season").is_in(list(seasons))).sort("kickoff_utc", "game_id")
    el = elo(sched)
    eff = efficiency(inp.pbp, sched)
    qg = qb_games(inp.pbp, sched)
    qb = expected_qb(inp, games, qg)
    inj = injury_load(inp, games)
    side_feats = eff.join(qb, on=["game_id", "team"], how="right").join(inj, on=["game_id", "team"])
    out = games.select(
        "game_id", "season", "game_type", "week", "kickoff_utc", "home_team", "away_team",
        (pl.col("location") == "Neutral").cast(pl.Float64).alias("neutral"),
        pl.col("div_game").cast(pl.Float64),
        pl.col("roof").is_in(["dome", "closed"]).cast(pl.Float64).alias("indoor"),
        pl.col("home_rest").cast(pl.Float64), pl.col("away_rest").cast(pl.Float64),
        pl.when(pl.col("result").is_null()).then(None).when(pl.col("result") > 0).then(1.0)
        .when(pl.col("result") < 0).then(0.0).otherwise(0.5).alias("home_win"),
        pl.col("result").cast(pl.Float64).alias("margin"), pl.col("total").cast(pl.Float64),
        pl.col("spread_line").alias("bench_spread_line"), pl.col("total_line").alias("bench_total_line"),
        _devig("home_moneyline", "away_moneyline").alias("bench_home_prob"),
    ).join(el, on="game_id", how="left")
    for side in ("home", "away"):
        sf = side_feats.rename({c: f"{side}_{c}" for c in side_feats.columns if c not in ("game_id", "team")})
        out = out.join(sf, left_on=["game_id", f"{side}_team"], right_on=["game_id", "team"], how="left")
    diff_cols = ["elo", "qb_rating", "qb_changed", "rest", "inj_out_off", "inj_out_def", "inj_q_off", "inj_q_def"] + \
        [f"{c}_ewm" for c in EFF_COLS + [f"{c}_allowed" for c in EFF_COLS]]
    out = out.with_columns([(pl.col(f"home_{c}") - pl.col(f"away_{c}")).alias(f"diff_{c}") for c in diff_cols])
    return out.with_columns((pl.col("diff_elo") + pl.col("elo_hfa")).alias("elo_edge"))


def run() -> None:
    inp = load_inputs()
    feats = build(inp, range(2016, 2100))
    feats.write_parquet(PROCESSED / "game_features.parquet")
    print(f"game_features: {feats.height} games {feats['season'].min()}-{feats['season'].max()}, "
          f"{len(feats.columns)} columns; QB from depth chart "
          f"{(feats['home_qb_source'] == 'depth_qb1').mean():.0%}")


if __name__ == "__main__":
    run()
