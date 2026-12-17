"""Pregame distribution of the game's total points, and P(total > line).

Models (walk-forward by season, as in win_prob: season S from models fit on FIRST..S-1):
- ridge_normal: ridge regression of the total on a compact feature set, normal errors with the
  training residual s.d.
- lgbm_normal: LightGBM mean, normal errors with the out-of-fold residual s.d.
- lgbm_quantile: LightGBM quantile regression at QUANTILES (sorted to be monotone); the CDF is
  interpolated between quantiles with normal tails beyond 5% / 95%.
Each is fit with and without weather (`_wx`): weather is the observed kickoff-hour weather, a
mild lookahead for pregame decisions (forecasts were not stored).
Benchmark: normal around the closing total line (nflverse), s.d. from training seasons.

Metrics on test seasons: mean pinball loss over QUANTILES, CRPS (from 99 quantiles), coverage
of the 80% and 90% central intervals, and log loss / Brier of P(total > closing line)
(pushes dropped).
Outputs: data/processed/totals_predictions.parquet (game_id, season, model, q05..q95, mu, sd)
         reports/models/totals_metrics.csv
Run: python -m src.models.totals
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.models.win_prob import FIRST, LGB_PARAMS, LGB_ROUNDS, REPORT, SEED, SIDE, TEST_SEASONS
from src.paths import PROCESSED

QUANTILES = np.round(np.arange(0.05, 0.951, 0.05), 2)
QCOLS = [f"q{int(round(q * 100)):02d}" for q in QUANTILES]
WEATHER = ["temperature_2m", "wind_speed_10m", "wind_gusts_10m", "precipitation", "snowfall"]
COMPACT = ["sum_points_ewm", "sum_points_allowed_ewm", "sum_plays_ewm", "sum_epa_ewm",
           "sum_epa_allowed_ewm", "indoor", "neutral"]


def load() -> pl.DataFrame:
    g = pl.read_parquet(PROCESSED / "game_features.parquet").filter(pl.col("season") >= FIRST)
    wx = pl.read_parquet(PROCESSED / "game_weather.parquet").select("game_id", *WEATHER)
    g = g.join(wx, on="game_id", how="left").with_columns(
        [pl.when(pl.col("indoor") == 1).then(0.0).otherwise(pl.col(c)).alias(c) for c in WEATHER[1:]])
    return g.with_columns([(pl.col(f"home_{c}") + pl.col(f"away_{c}")).alias(f"sum_{c}")
                           for c in ("points_ewm", "points_allowed_ewm", "plays_ewm", "epa_ewm", "epa_allowed_ewm")])


def lgb_cols(weather: bool) -> list[str]:
    return ["indoor", "neutral", "div_game"] + [f"{s}_{c}" for s in ("home", "away") for c in SIDE] + \
        (WEATHER if weather else [])


def cdf_from_quantiles(qvals: np.ndarray, x: np.ndarray) -> np.ndarray:
    """P(total <= x) per row from sorted quantile values, normal tails outside [q05, q95]."""
    lo, hi = qvals[:, 0], qvals[:, -1]
    sd = np.maximum((hi - lo) / (2 * norm.ppf(QUANTILES[-1])), 1e-6)
    inner = np.array([np.interp(xi, qv, QUANTILES) for xi, qv in zip(x, qvals)])
    below = QUANTILES[0] * 2 * norm.cdf((x - lo) / sd)
    above = 1 - (1 - QUANTILES[-1]) * 2 * norm.cdf(-(x - hi) / sd)
    return np.where(x < lo, below, np.where(x > hi, above, inner))


def fit_predict(train: pl.DataFrame, test: pl.DataFrame) -> list[pl.DataFrame]:
    out = []
    ytr = train["total"].to_numpy()
    for wx in (False, True):
        tag = "_wx" if wx else ""
        cols = COMPACT + (WEATHER if wx else [])
        Xtr = train.select(cols).fill_null(0).to_numpy()
        sc = StandardScaler().fit(Xtr)
        r = Ridge(alpha=10.0).fit(sc.transform(Xtr), ytr)
        sd = float(np.std(ytr - r.predict(sc.transform(Xtr))))
        mu = r.predict(sc.transform(test.select(cols).fill_null(0).to_numpy()))
        out.append(_normal(test, f"ridge_normal{tag}", mu, sd))

        lc = lgb_cols(wx)
        params = {**LGB_PARAMS, "objective": "regression"}
        m = lgb.train(params, lgb.Dataset(train.select(lc).to_numpy(), ytr), num_boost_round=LGB_ROUNDS)
        sd = _oof_sd(train.select(lc).to_numpy(), ytr, params)
        out.append(_normal(test, f"lgbm_normal{tag}", m.predict(test.select(lc).to_numpy()), sd))

        qv = np.column_stack([
            lgb.train({**LGB_PARAMS, "objective": "quantile", "alpha": float(q)},
                      lgb.Dataset(train.select(lc).to_numpy(), ytr), num_boost_round=LGB_ROUNDS)
            .predict(test.select(lc).to_numpy()) for q in QUANTILES])
        qv.sort(axis=1)
        out.append(test.select("game_id").with_columns(
            [pl.Series(c, qv[:, i]) for i, c in enumerate(QCOLS)] + [pl.lit(f"lgbm_quantile{tag}").alias("model")]))
    return out


def _oof_sd(X: np.ndarray, y: np.ndarray, params: dict, folds: int = 5) -> float:
    """Residual s.d. from out-of-fold predictions (in-sample residuals are too small for trees)."""
    idx = np.arange(len(y)) % folds
    res = np.empty(len(y))
    for k in range(folds):
        m = lgb.train(params, lgb.Dataset(X[idx != k], y[idx != k]), num_boost_round=LGB_ROUNDS)
        res[idx == k] = y[idx == k] - m.predict(X[idx == k])
    return float(np.std(res))


def _normal(test: pl.DataFrame, name: str, mu: np.ndarray, sd: float) -> pl.DataFrame:
    return test.select("game_id").with_columns(
        [pl.Series(c, mu + sd * norm.ppf(q)) for c, q in zip(QCOLS, QUANTILES)]
        + [pl.Series("mu", mu), pl.lit(sd).alias("sd"), pl.lit(name).alias("model")])


def evaluate(pred: pl.DataFrame, g: pl.DataFrame) -> pl.DataFrame:
    d = pred.join(g.select("game_id", "season", "total", "bench_total_line"), on=["game_id", "season"])
    qv = d.select(QCOLS).to_numpy()
    y = d["total"].to_numpy()
    pin = np.mean([np.maximum(q * (y - qv[:, i]), (q - 1) * (y - qv[:, i])) for i, q in enumerate(QUANTILES)], axis=0)
    dense = np.linspace(0.01, 0.99, 99)
    # CRPS ~ 2 x mean pinball over a dense quantile grid (quantiles read off the fitted CDF)
    grid = np.linspace(-20, 120, 1401)
    cdf = np.column_stack([cdf_from_quantiles(qv, np.full(len(y), x)) for x in grid])
    dq = np.array([grid[np.minimum(np.searchsorted(row, dense), len(grid) - 1)] for row in cdf])
    crps = 2 * np.mean([np.maximum(q * (y - dq[:, i]), (q - 1) * (y - dq[:, i])) for i, q in enumerate(dense)], axis=0)
    line = d["bench_total_line"].to_numpy()
    p_over = 1 - cdf_from_quantiles(qv, np.nan_to_num(line, nan=0.0))
    d = d.with_columns(pl.Series("pinball", pin), pl.Series("crps", crps), pl.Series("p_over", p_over),
                       pl.Series("in80", (y >= qv[:, 1]) & (y <= qv[:, -2])),
                       pl.Series("in90", (y >= qv[:, 0]) & (y <= qv[:, -1])))
    ov = pl.col("total") > pl.col("bench_total_line")
    pc = pl.col("p_over").clip(1e-6, 1 - 1e-6)
    scored = pl.col("bench_total_line").is_not_null() & (pl.col("total") != pl.col("bench_total_line"))
    return d.group_by("model").agg(
        pl.len().alias("games"), pl.col("pinball").mean(), pl.col("crps").mean(),
        pl.col("in80").mean().alias("cover80"), pl.col("in90").mean().alias("cover90"),
        (-(ov.cast(pl.Float64) * pc.log() + (1 - ov.cast(pl.Float64)) * (1 - pc).log())).filter(scored).mean().alias("over_log_loss"),
        ((pl.col("p_over") - ov.cast(pl.Float64)) ** 2).filter(scored).mean().alias("over_brier"))


def run() -> None:
    np.random.seed(SEED)
    g = load().filter(pl.col("total").is_not_null())
    preds = []
    for s in TEST_SEASONS:
        test = g.filter(pl.col("season") == s)
        train = g.filter(pl.col("season") < s)
        if test.height == 0:
            continue
        for df in fit_predict(train, test):
            preds.append(df.with_columns(pl.lit(s).alias("season")))
        sd = float((train["total"] - train["bench_total_line"]).drop_nulls().std())
        b = test.drop_nulls("bench_total_line")
        preds.append(_normal(b, "closing_line_normal", b["bench_total_line"].to_numpy(), sd)
                     .with_columns(pl.lit(s).alias("season")))
    pred = pl.concat(preds, how="diagonal_relaxed")
    pred.write_parquet(PROCESSED / "totals_predictions.parquet")
    common = pred.filter(pl.col("model") == "closing_line_normal")["game_id"]
    pred = pred.filter(pl.col("game_id").is_in(common.implode()))
    REPORT.mkdir(parents=True, exist_ok=True)
    rows = [evaluate(pred.filter(pl.col("season") <= 2025), g).with_columns(pl.lit("2021-2025").alias("seasons")),
            evaluate(pred.filter(pl.col("season") == 2026), g).with_columns(pl.lit("2026").alias("seasons"))]
    m = pl.concat(rows).sort("seasons", "crps")
    m.write_csv(REPORT / "totals_metrics.csv")
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(12)
    print(m.filter(pl.col("seasons") == "2021-2025"))


if __name__ == "__main__":
    run()
