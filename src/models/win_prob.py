"""Pregame win probability: Elo and logistic baselines, LightGBM, calibrated, walk-forward.

Each game is used from both teams' points of view (features as team minus opponent, plus a
home indicator: 1 home, -1 away, 0 neutral), so the models are symmetric by construction;
P(home win) averages the home-view prediction and 1 - the away-view prediction.

Walk-forward by season: season S is predicted by models fit on seasons FIRST..S-1 (raw);
the `_cal` variants apply a Platt map fit on the raw out-of-sample predictions of S-2 and S-1. Hyper-parameters are fixed in advance (no tuning on any test season). Ties are
dropped from fitting and scoring. The closing moneyline (nflverse, de-vigged) is a benchmark,
never an input.

Outputs: data/processed/win_prob_predictions.parquet (game_id, season, model, p_home)
         reports/models/win_prob_metrics.csv, win_prob_reliability.csv, win_prob_reliability.png
Run: python -m src.models.win_prob
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.paths import PROCESSED, ROOT

SEED = 20261029
FIRST = 2016
TEST_SEASONS = range(2021, 2027)
REPORT = ROOT / "reports" / "models"

SIDE = ["elo", "qb_rating", "qb_dropbacks_before", "qb_changed", "rest", "inj_out_off", "inj_out_def",
        "inj_q_off", "inj_q_def", "games_this_season"] + \
    [f"{c}{s}" for c in ("epa", "pass_epa", "rush_epa", "success", "epa_allowed", "pass_epa_allowed",
                         "rush_epa_allowed", "success_allowed", "plays", "plays_allowed", "points",
                         "points_allowed") for s in ("_ewm", "_std")]
COMPACT = ["d_elo", "d_qb_rating", "d_epa_ewm", "d_epa_allowed_ewm", "d_inj_out_off",
           "d_inj_out_def", "d_rest", "home"]
LGB_PARAMS = dict(objective="binary", learning_rate=0.02, num_leaves=7, min_data_in_leaf=40,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                  verbose=-1, seed=SEED, deterministic=True)
LGB_ROUNDS = 400


def perspectives(g: pl.DataFrame) -> pl.DataFrame:
    """Two rows per game: team = home (home=1, or 0 if neutral) and team = away (home=-1 or 0)."""
    def view(me: str, opp: str, sign: float) -> pl.DataFrame:
        cols = [pl.col("game_id"), pl.col("season"), pl.lit(me).alias("view"),
                (pl.lit(sign) * (1 - pl.col("neutral"))).alias("home"), pl.col("div_game"),
                pl.col("indoor").fill_null(0)]
        cols += [pl.col(f"{me}_{c}").alias(f"t_{c}") for c in SIDE]
        cols += [pl.col(f"{opp}_{c}").alias(f"o_{c}") for c in SIDE]
        cols += [(pl.col(f"{me}_{c}") - pl.col(f"{opp}_{c}")).alias(f"d_{c}") for c in SIDE]
        y = pl.col("home_win") if sign > 0 else 1 - pl.col("home_win")
        return g.select(*cols, y.alias("y"), (pl.lit(sign) * pl.col("margin")).alias("y_margin"))
    return pl.concat([view("home", "away", 1.0), view("away", "home", -1.0)])


def lgb_features() -> list[str]:
    return ["home", "div_game", "indoor"] + [f"{p}_{c}" for p in ("t", "o", "d") for c in SIDE]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Platt:
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6).fit(_logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p):
        return self.m.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


def _combine(view_df: pl.DataFrame, p: np.ndarray) -> pl.DataFrame:
    """Average the two views of each game into P(home win)."""
    d = view_df.select("game_id", "view").with_columns(pl.Series("p", p))
    return (d.with_columns(pl.when(pl.col("view") == "home").then(pl.col("p")).otherwise(1 - pl.col("p")).alias("ph"))
            .group_by("game_id").agg(pl.col("ph").mean().alias("p_home")))


def fit_raw(train: pl.DataFrame) -> dict:
    """Fit every model on `train`; return name -> function(games) -> DataFrame(game_id, p_home)."""
    from scipy.stats import norm
    tr = perspectives(train)
    models = {"elo": lambda g: g.select("game_id", pl.Series("p_home", 1 / (1 + 10 ** (-g["elo_edge"].to_numpy() / 400))))}

    def views(g, cols, fill=True):
        x = perspectives(g).select(cols)
        return (x.fill_null(0) if fill else x).to_numpy()

    def logistic(cols):
        sc = StandardScaler().fit(tr.select(cols).fill_null(0).to_numpy())
        m = LogisticRegression(C=0.5, max_iter=2000).fit(sc.transform(tr.select(cols).fill_null(0).to_numpy()), tr["y"])
        return lambda g: _combine(perspectives(g), m.predict_proba(sc.transform(views(g, cols)))[:, 1])

    def margin_ridge(cols):
        from sklearn.linear_model import Ridge
        X = tr.select(cols).fill_null(0).to_numpy()
        sc = StandardScaler().fit(X)
        m = Ridge(alpha=10.0).fit(sc.transform(X), tr["y_margin"])
        sd = float(np.std(tr["y_margin"].to_numpy() - m.predict(sc.transform(X))))
        return lambda g: _combine(perspectives(g), norm.cdf(m.predict(sc.transform(views(g, cols))) / sd))

    def lgbm(cols, objective):
        y = tr["y"] if objective == "binary" else tr["y_margin"]
        m = lgb.train({**LGB_PARAMS, "objective": objective},
                      lgb.Dataset(tr.select(cols).to_numpy(), y.to_numpy()), num_boost_round=LGB_ROUNDS)
        if objective == "binary":
            return lambda g: _combine(perspectives(g), m.predict(views(g, cols, fill=False)))
        sd = float(np.std(y.to_numpy() - m.predict(tr.select(cols).to_numpy())))
        return lambda g: _combine(perspectives(g), norm.cdf(m.predict(views(g, cols, fill=False)) / sd))

    models["logit_elo"] = logistic(["d_elo", "home"])
    models["logit"] = logistic(COMPACT)
    models["margin_ridge"] = margin_ridge(COMPACT)
    models["lgbm"] = lgbm(lgb_features(), "binary")
    models["lgbm_margin"] = lgbm(lgb_features(), "regression")
    return models


def metrics(df: pl.DataFrame) -> pl.DataFrame:
    p = pl.col("p_home").clip(1e-6, 1 - 1e-6)
    return df.group_by("model").agg(
        pl.len().alias("games"),
        (-(pl.col("home_win") * p.log() + (1 - pl.col("home_win")) * (1 - p).log())).mean().alias("log_loss"),
        ((pl.col("p_home") - pl.col("home_win")) ** 2).mean().alias("brier"),
        pl.col("p_home").mean().alias("mean_p"), pl.col("home_win").mean().alias("home_win_rate"))


def reliability(df: pl.DataFrame, bins: int = 10) -> pl.DataFrame:
    return (df.with_columns((pl.col("p_home") * bins).floor().clip(0, bins - 1).alias("bin"))
            .group_by("model", "bin").agg(pl.len().alias("n"), pl.col("p_home").mean().alias("mean_p"),
                                          pl.col("home_win").mean().alias("win_rate")).sort("model", "bin"))


def walk_forward(g: pl.DataFrame) -> pl.DataFrame:
    """Raw out-of-sample predictions: season s from models fit on seasons FIRST..s-1."""
    out = []
    for s in range(FIRST + 2, max(TEST_SEASONS) + 1):
        test = g.filter(pl.col("season") == s)
        if test.height == 0:
            continue
        for name, f in fit_raw(g.filter(pl.col("season") < s)).items():
            out.append(f(test).with_columns(pl.lit(name).alias("model"), pl.lit(s).alias("season")))
    return pl.concat(out)


def calibrate(raw: pl.DataFrame, g: pl.DataFrame) -> pl.DataFrame:
    """Platt-calibrate season S with a map fit on the out-of-sample predictions of S-2 and S-1."""
    lab = raw.join(g.select("game_id", "home_win"), on="game_id")
    out = []
    for (name, s), grp in raw.filter(pl.col("season").is_in(list(TEST_SEASONS))).group_by("model", "season"):
        hist = lab.filter(pl.col("model") == name, pl.col("season").is_in([s - 2, s - 1]))
        cal = Platt().fit(hist["p_home"].to_numpy(), hist["home_win"].to_numpy())
        out.append(grp.with_columns(pl.Series("p_home", cal.predict(grp["p_home"].to_numpy())),
                                    pl.lit(f"{name}_cal").alias("model")))
    return pl.concat(out)


def run() -> None:
    np.random.seed(SEED)
    g = pl.read_parquet(PROCESSED / "game_features.parquet").filter(
        pl.col("home_win").is_not_null(), pl.col("home_win") != 0.5, pl.col("season") >= FIRST)
    raw = walk_forward(g)
    bench = g.filter(pl.col("season").is_in(list(TEST_SEASONS))).select(
        "game_id", "season", pl.col("bench_home_prob").alias("p_home"), pl.lit("closing_line").alias("model")).drop_nulls()
    pred = pl.concat([raw.filter(pl.col("season").is_in(list(TEST_SEASONS))), calibrate(raw, g), bench],
                     how="diagonal_relaxed")
    pred.write_parquet(PROCESSED / "win_prob_predictions.parquet")

    REPORT.mkdir(parents=True, exist_ok=True)
    ev = pred.join(g.select("game_id", "home_win"), on="game_id")
    # score every model on the same games (closing line exists for all but a few)
    common = ev.filter(pl.col("model") == "closing_line")["game_id"]
    ev = ev.filter(pl.col("game_id").is_in(common.implode()))
    rows = [metrics(ev.filter(pl.col("season") <= 2025)).with_columns(pl.lit("2021-2025").alias("seasons")),
            metrics(ev).with_columns(pl.lit("2021-2026").alias("seasons"))]
    for s in TEST_SEASONS:
        rows.append(metrics(ev.filter(pl.col("season") == s)).with_columns(pl.lit(str(s)).alias("seasons")))
    m = pl.concat(rows).sort("seasons", "log_loss")
    m.write_csv(REPORT / "win_prob_metrics.csv")
    rel = reliability(ev)
    rel.write_csv(REPORT / "win_prob_reliability.csv")
    _plot(rel)
    pl.Config.set_tbl_rows(60)
    print(m.filter(pl.col("seasons").is_in(["2021-2025", "2026"])))


def _plot(rel: pl.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="0.7", lw=1)
    for name in ("closing_line", "elo", "margin_ridge", "lgbm_margin"):
        r = rel.filter(pl.col("model") == name, pl.col("n") >= 10)
        ax.plot(r["mean_p"], r["win_rate"], marker="o", ms=3, label=name)
    ax.set_xlabel("Predicted P(home win)")
    ax.set_ylabel("Home win rate")
    ax.set_title("Pregame win probability, test seasons 2021-2026")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORT / "win_prob_reliability.png", dpi=150)


if __name__ == "__main__":
    run()
