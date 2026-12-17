"""In-game win probability on a play-level game-state table, benchmarked against nflfastR `wp`.

Play table (2016-, one row per play with a possession team): season, week, qtr, clock
(game/half seconds remaining), score differential, down, distance, yardline, possession,
timeouts, home flag of the possession team, and pregame strength from `game_features`
(Elo edge and expected-QB rating difference, possession-team perspective). Label: possession
team wins (ties dropped).

Models: logistic baseline (score diff, diff / sqrt(time), strength, field position) and
LightGBM (monotone increasing in score differential and strength). Walk-forward by season:
fit on seasons <= S-2, isotonic calibration on S-1, score S. Benchmarks: nflfastR `wp` and
`vegas_wp` (the latter uses the closing spread, i.e. market information). nflfastR's model was
fit on data that includes these seasons, so it is an in-sample benchmark.
Outputs: reports/models/inplay_wp_metrics.csv
Run: python -m src.models.inplay_wp
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.features.team_features import FRANCHISE, _read
from src.models.win_prob import LGB_PARAMS, REPORT, SEED, TEST_SEASONS
from src.paths import PROCESSED

FEATURES = ["score_differential", "diff_time_ratio", "game_seconds_remaining", "half_seconds_remaining",
            "qtr", "down", "ydstogo", "yardline_100", "pos_home", "posteam_timeouts_remaining",
            "defteam_timeouts_remaining", "pos_elo_edge", "pos_qb_diff"]
LOGIT = ["score_differential", "diff_time_ratio", "pos_elo_edge", "pos_qb_diff", "yardline_100", "pos_home"]


def play_table() -> pl.DataFrame:
    cols = ["game_id", "play_id", "season", "week", "qtr", "game_seconds_remaining", "half_seconds_remaining",
            "score_differential", "down", "ydstogo", "yardline_100", "posteam", "home_team",
            "posteam_timeouts_remaining", "defteam_timeouts_remaining", "wp", "vegas_wp"]
    p = (_read("pbp", columns=cols).filter(pl.col("season") >= 2016)
         .drop_nulls(["posteam", "game_seconds_remaining", "score_differential", "wp"])
         .with_columns(pl.col("posteam").replace(FRANCHISE), pl.col("home_team").replace(FRANCHISE)))
    g = pl.read_parquet(PROCESSED / "game_features.parquet").select(
        "game_id", "home_win", "elo_edge", "diff_qb_rating", "neutral")
    p = p.join(g, on="game_id").filter(pl.col("home_win").is_not_null(), pl.col("home_win") != 0.5)
    home = pl.col("posteam") == pl.col("home_team")
    sign = pl.when(home).then(1.0).otherwise(-1.0)
    return p.with_columns(
        (sign * (1 - pl.col("neutral"))).alias("pos_home"),
        (sign * pl.col("elo_edge")).alias("pos_elo_edge"),
        (sign * pl.col("diff_qb_rating")).alias("pos_qb_diff"),
        (pl.col("score_differential") / (pl.col("game_seconds_remaining") + 1).sqrt()).alias("diff_time_ratio"),
        pl.when(home).then(pl.col("home_win")).otherwise(1 - pl.col("home_win")).alias("y"))


def fit(train: pl.DataFrame):
    sc = StandardScaler().fit(train.select(LOGIT).fill_null(0).to_numpy())
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(train.select(LOGIT).fill_null(0).to_numpy()), train["y"])
    mono = [1 if c in ("score_differential", "diff_time_ratio", "pos_elo_edge", "pos_qb_diff") else 0 for c in FEATURES]
    gbm = lgb.train({**LGB_PARAMS, "objective": "binary", "num_leaves": 31, "min_data_in_leaf": 200,
                     "monotone_constraints": mono}, lgb.Dataset(train.select(FEATURES).to_numpy(), train["y"].to_numpy()),
                    num_boost_round=600)
    return {"logit": lambda d: lr.predict_proba(sc.transform(d.select(LOGIT).fill_null(0).to_numpy()))[:, 1],
            "lgbm": lambda d: gbm.predict(d.select(FEATURES).to_numpy())}


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), "brier": float(np.mean((p - y) ** 2))}


def run() -> None:
    np.random.seed(SEED)
    plays = play_table()
    rows = []
    for s in TEST_SEASONS:
        train, cal, test = (plays.filter(pl.col("season") <= s - 2), plays.filter(pl.col("season") == s - 1),
                            plays.filter(pl.col("season") == s))
        if test.height == 0:
            continue
        models = fit(train)
        y = test["y"].to_numpy()
        for name, f in models.items():
            iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(f(cal), cal["y"].to_numpy())
            raw = f(test)
            rows.append({"season": s, "model": name, "plays": len(y), **metrics(raw, y)})
            rows.append({"season": s, "model": f"{name}_cal", "plays": len(y), **metrics(iso.predict(raw), y)})
        for b in ("wp", "vegas_wp"):
            ok = test[b].is_not_null().to_numpy()
            rows.append({"season": s, "model": f"nflfastR_{b}", "plays": int(ok.sum()),
                         **metrics(test[b].to_numpy()[ok], y[ok])})
    m = pl.DataFrame(rows)
    REPORT.mkdir(parents=True, exist_ok=True)
    m.write_csv(REPORT / "inplay_wp_metrics.csv")
    summ = (m.with_columns(pl.when(pl.col("season") <= 2025).then(pl.lit("2021-2025")).otherwise(pl.lit("2026")).alias("period"))
            .group_by("period", "model").agg((pl.col("log_loss") * pl.col("plays")).sum() / pl.col("plays").sum(),
                                             (pl.col("brier") * pl.col("plays")).sum() / pl.col("plays").sum(),
                                             pl.col("plays").sum()).sort("period", "log_loss"))
    print(summ)


if __name__ == "__main__":
    run()
