"""Player-prop distributions: P(plays) x P(stat > line | plays), walk-forward by season.

Polymarket resolves Over/Yes as a loss when the player is inactive or does not play (no void),
so P(Over) = P(plays) * P(stat > line | plays) and P(Under) = 1 - P(Over).

Models (season S from models fit on seasons < S, S in TEST_SEASONS):
- P(plays): LightGBM classifier on every candidate (availability, role, injury report).
- counts (receptions, attempts, completions, passing TDs, rush+rec TDs): LightGBM Poisson mean;
  negative binomial with size r fit by moments on out-of-fold residuals, separately per
  snap-share bucket (Poisson if no over-dispersion). Discrete outcomes make a count distribution the natural choice.
- yardage (receiving, rushing, passing): LightGBM quantile regression at 19 quantiles
  (sorted), CDF interpolated with normal tails (`totals.cdf_from_quantiles`). Yardage is
  continuous-ish, skewed and has a mass near zero, so no parametric family is assumed.
Benchmarks (same P(plays)): season-to-date average (fallback last season, then position prior)
and a position x depth-rank average, as Poisson (counts) or normal with the training s.d.

Evaluation on test seasons, players with a regular role (shrunk snap share >= MIN_ROLE):
conditional CRPS and 80% coverage on played rows; log loss / Brier of P(Over) at representative
lines on all candidate rows (DNP rows count as Under).
Outputs: data/processed/prop_predictions.parquet, reports/models/props_*.csv
Interface: predict_prop_prob(player_id, game_id, stat, line, side)
Run: python -m src.models.props [--eval-only]
"""
from __future__ import annotations

from functools import lru_cache

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import nbinom, norm, poisson

from src.models.totals import QCOLS, QUANTILES, cdf_from_quantiles
from src.models.win_prob import LGB_PARAMS, LGB_ROUNDS, REPORT, SEED, TEST_SEASONS
from src.paths import PROCESSED

MIN_ROLE = 0.25
# market stat -> (label column, kind, positions, representative lines)
STAT_SPECS = {
    "receiving_yards": ("receiving_yards", "quantile", ["WR", "TE", "RB"], [24.5, 49.5, 74.5]),
    "rushing_yards": ("rushing_yards", "quantile", ["RB", "QB"], [29.5, 49.5, 69.5]),
    "passing_yards": ("passing_yards", "quantile", ["QB"], [199.5, 239.5, 274.5]),
    "receptions": ("receptions", "count", ["WR", "TE", "RB"], [2.5, 4.5, 6.5]),
    "passing_attempts": ("attempts", "count", ["QB"], [29.5, 34.5]),
    "passing_completions": ("completions", "count", ["QB"], [19.5, 22.5]),
    "passing_touchdowns": ("passing_tds", "count", ["QB"], [0.5, 1.5, 2.5]),
    "anytime_touchdowns": ("tds", "count", ["RB", "WR", "TE"], [0.5]),
    "two_plus_touchdowns": ("tds", "count", ["RB", "WR", "TE"], [1.5]),
}
CATS = {"pos": ["QB", "RB", "WR", "TE"],
        "inj_status": ["None", "Questionable", "Doubtful", "Out"],
        "practice_status": None}
PLAY_FEATURES = ["offense_pct_shr", "offense_pct_ewm", "n_played", "n_season", "days_since_played",
                 "played_last_team_game", "depth_rank", "target_share", "carry_share", "side",
                 "teammates_out_target_share", "teammates_out_carry_share"]


def _encode(df: pl.DataFrame) -> pl.DataFrame:
    out = []
    for c, levels in CATS.items():
        lv = levels or sorted(df[c].unique().to_list())
        out.append(pl.col(c).replace_strict(lv, list(range(len(lv))), default=len(lv)).cast(pl.Float64).alias(f"{c}_code"))
    return df.with_columns(out)


def stat_features(df: pl.DataFrame, label: str) -> list[str]:
    base = [c for c in df.columns if c.endswith(("_shr", "_ewm", "_std", "_lastseason"))
            or c.startswith("ctx_")]
    opp = [f"opp_{label}_allowed"] if f"opp_{label}_allowed" in df.columns else []
    return sorted(set(base + opp + PLAY_FEATURES + ["pos_code", "inj_status_code", "practice_status_code"]))


def _fit(params, X, y, rounds=LGB_ROUNDS):
    return lgb.train(params, lgb.Dataset(X, y), num_boost_round=rounds)


ROLE_BUCKETS = [0.5, 0.8]   # offensive snap-share cut points for the NB size


def role_bucket(share: np.ndarray) -> np.ndarray:
    return np.digitize(np.nan_to_num(share, nan=0.0), ROLE_BUCKETS)


def nb_size(X, y, params, bucket, folds=5) -> dict[int, float]:
    """NB size r per role bucket from out-of-fold Poisson means: Var = mu + mu^2 / r.

    One r for everyone is too narrow for part-time players (a backup QB throws 0 or 30 passes);
    r = inf means Poisson (no over-dispersion in that bucket).
    """
    idx = np.arange(len(y)) % folds
    mu = np.empty(len(y))
    for k in range(folds):
        mu[idx == k] = _fit(params, X[idx != k], y[idx != k]).predict(X[idx == k])
    out = {}
    for b in range(len(ROLE_BUCKETS) + 1):
        m = bucket == b
        excess = np.sum((y[m] - mu[m]) ** 2 - mu[m])
        out[b] = float(np.sum(mu[m] ** 2) / excess) if m.any() and excess > 0 else np.inf
    return out


def count_sf(line: float, mu: np.ndarray, r: np.ndarray) -> np.ndarray:
    """P(Y > line) for Y ~ NB(mean mu, size r) row by row (Poisson where r is inf)."""
    k = np.floor(line)
    r = np.broadcast_to(np.asarray(r, dtype=float), mu.shape)
    fin = np.isfinite(r)
    out = poisson.sf(k, mu)
    out[fin] = nbinom.sf(k, r[fin], r[fin] / (r[fin] + mu[fin]))
    return out


def fit_season(df: pl.DataFrame, s: int) -> pl.DataFrame:
    """Predictions for season s from models fit on earlier seasons."""
    train, test = df.filter(pl.col("season") < s), df.filter(pl.col("season") == s)
    feats_play = PLAY_FEATURES + ["pos_code", "inj_status_code", "practice_status_code"]
    clf = _fit({**LGB_PARAMS, "objective": "binary"}, train.select(feats_play).to_numpy(), train["played"].to_numpy())
    test = test.with_columns(pl.Series("p_play", clf.predict(test.select(feats_play).to_numpy())))
    out = []
    done = {}
    for stat, (label, kind, positions, _) in STAT_SPECS.items():
        tr = train.filter(pl.col("played") == 1, pl.col("pos").is_in(positions))
        te = test.filter(pl.col("pos").is_in(positions))
        cols = stat_features(df, label)
        key = (label, tuple(positions))
        if key not in done:
            Xtr, ytr, Xte = tr.select(cols).to_numpy(), tr[label].to_numpy(), te.select(cols).to_numpy()
            if kind == "count":
                params = {**LGB_PARAMS, "objective": "poisson"}
                mu = _fit(params, Xtr, ytr).predict(Xte)
                sizes = nb_size(Xtr, ytr, params, role_bucket(tr["offense_pct_shr"].to_numpy()))
                r = np.array([sizes[b] for b in role_bucket(te["offense_pct_shr"].to_numpy())])
                done[key] = te.select("game_id", "gsis_id", "p_play").with_columns(
                    pl.Series("mu", mu), pl.Series("size", r))
            else:
                qv = np.column_stack([_fit({**LGB_PARAMS, "objective": "quantile", "alpha": float(q)}, Xtr, ytr).predict(Xte)
                                      for q in QUANTILES])
                qv.sort(axis=1)
                done[key] = te.select("game_id", "gsis_id", "p_play").with_columns(
                    [pl.Series(c, qv[:, i]) for i, c in enumerate(QCOLS)])
            # benchmarks
            std = pl.coalesce(f"{label}_std", f"{label}_lastseason", f"{label}_prior")
            role = (tr.group_by("pos", "depth_rank").agg(pl.col(label).mean().alias("_role")))
            te_b = te.join(role, on=["pos", "depth_rank"], how="left").with_columns(
                pl.coalesce("_role", f"{label}_prior").alias("_role"))
            sd = float(tr[label].std())
            done[key] = done[key].with_columns(te.select(std.alias("bench_std_mean"))["bench_std_mean"],
                                               te_b["_role"].alias("bench_role_mean"), pl.lit(sd).alias("bench_sd"))
        out.append(done[key].with_columns(pl.lit(stat).alias("stat"), pl.lit(kind).alias("kind"),
                                          pl.lit(s).alias("season")))
    return pl.concat(out, how="diagonal_relaxed")


def over_prob(pred: pl.DataFrame, line: float, model: str = "model") -> np.ndarray:
    """P(Over line) including P(plays), for the model or a benchmark."""
    kind = pred["kind"][0]
    p_play = pred["p_play"].to_numpy()
    if model == "model":
        if kind == "count":
            cond = count_sf(line, pred["mu"].to_numpy(), pred["size"].to_numpy())
        else:
            cond = 1 - cdf_from_quantiles(pred.select(QCOLS).to_numpy(), np.full(pred.height, line))
    else:
        m = np.maximum(pred[f"bench_{model}_mean"].to_numpy(), 1e-6)
        cond = poisson.sf(np.floor(line), m) if kind == "count" else norm.sf(line, m, pred["bench_sd"][0])
    return p_play * cond


def count_cdf(k: np.ndarray, mu: np.ndarray, r: np.ndarray) -> np.ndarray:
    """CDF at integer grid k (columns) for each row's NB(mu, r) or Poisson(mu)."""
    F = poisson.cdf(k[None, :], mu[:, None])
    fin = np.isfinite(r)
    F[fin] = nbinom.cdf(k[None, :], r[fin, None], (r[fin] / (r[fin] + mu[fin]))[:, None])
    return F


def crps_count(mu, r, y, kmax=80):
    k = np.arange(kmax + 1)
    F = count_cdf(k, mu, r)
    return np.sum((F - (y[:, None] <= k[None, :])) ** 2, axis=1)


def evaluate(pred: pl.DataFrame, df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows, rel = [], []
    for stat, (label, kind, positions, lines) in STAT_SPECS.items():
        d = (pred.filter(pl.col("stat") == stat)
             .join(df.select("game_id", "gsis_id", "played", label, "offense_pct_shr"), on=["game_id", "gsis_id"])
             .filter(pl.col("offense_pct_shr") >= MIN_ROLE))
        for period, dd in (("2021-2025", d.filter(pl.col("season") <= 2025)), ("2026", d.filter(pl.col("season") == 2026))):
            if dd.height == 0:
                continue
            pp = dd.filter(pl.col("played") == 1)
            y = pp[label].to_numpy()
            if kind == "count":
                mu, r = pp["mu"].to_numpy(), pp["size"].to_numpy()
                crps = float(np.mean(crps_count(mu, r, y)))
                F = count_cdf(np.arange(81), mu, r)
                lo = np.argmax(F >= 0.1, axis=1)
                hi = np.argmax(F >= 0.9, axis=1)
            else:
                qv = pp.select(QCOLS).to_numpy()
                crps = float(np.mean([2 * np.mean(np.maximum(q * (y - qv[:, i]), (q - 1) * (y - qv[:, i])))
                                      for i, q in enumerate(QUANTILES)]))
                lo, hi = qv[:, 1], qv[:, -2]
            cover80 = float(np.mean((y >= lo) & (y <= hi)))
            yp, pp_ = dd["played"].to_numpy(), np.clip(dd["p_play"].to_numpy(), 1e-6, 1 - 1e-6)
            play_ll = float(-np.mean(yp * np.log(pp_) + (1 - yp) * np.log(1 - pp_)))
            for line in lines:
                yo = ((dd["played"] == 1) & (dd[label] > line)).cast(pl.Float64).to_numpy()
                for model in ("model", "std", "role"):
                    p = np.clip(over_prob(dd, line, model), 1e-6, 1 - 1e-6)
                    rows.append({"stat": stat, "period": period, "line": line, "model": model, "n": len(yo),
                                 "over_rate": yo.mean(), "mean_p": p.mean(),
                                 "log_loss": float(-np.mean(yo * np.log(p) + (1 - yo) * np.log(1 - p))),
                                 "brier": float(np.mean((p - yo) ** 2)),
                                 "cond_crps": crps if model == "model" else None,
                                 "cond_cover80": cover80 if model == "model" else None,
                                 "plays_log_loss": play_ll})
                    if model == "model" and period == "2021-2025":
                        b = np.clip(np.floor(p * 10), 0, 9)
                        for k in range(10):
                            m = b == k
                            if m.sum():
                                rel.append({"stat": stat, "line": line, "bin": k, "n": int(m.sum()),
                                            "mean_p": float(p[m].mean()), "over_rate": float(yo[m].mean())})
    return pl.DataFrame(rows), pl.DataFrame(rel)


def run(eval_only: bool = False) -> None:
    np.random.seed(SEED)
    df = _encode(pl.read_parquet(PROCESSED / "player_features.parquet"))
    if eval_only:
        pred = pl.read_parquet(PROCESSED / "prop_predictions.parquet")
    else:
        pred = pl.concat([fit_season(df, s) for s in TEST_SEASONS], how="diagonal_relaxed")
        pred.write_parquet(PROCESSED / "prop_predictions.parquet")
    m, rel = evaluate(pred, df)
    REPORT.mkdir(parents=True, exist_ok=True)
    m.write_csv(REPORT / "props_metrics.csv")
    rel.write_csv(REPORT / "props_reliability.csv")
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(12)
    print(m.filter(pl.col("period") == "2021-2025").select("stat", "line", "model", "n", "over_rate", "mean_p", "log_loss", "cond_crps", "cond_cover80"))


@lru_cache(maxsize=1)
def _pred_table() -> pl.DataFrame:
    return pl.read_parquet(PROCESSED / "prop_predictions.parquet")


def predict_prop_prob(player_id: str, game_id: str, stat: str, line: float, side: str) -> float:
    """P(side wins) for a Polymarket prop. side: over/under (yes/no for TD markets).

    DNP resolves Over/Yes as a loss, so Under/No = 1 - Over/Yes.
    """
    row = _pred_table().filter(pl.col("gsis_id") == player_id, pl.col("game_id") == game_id, pl.col("stat") == stat)
    if row.height != 1:
        raise KeyError(f"no prediction for {player_id} {game_id} {stat}")
    p_over = float(over_prob(row, line)[0])
    return p_over if side.lower() in ("over", "yes") else 1 - p_over


if __name__ == "__main__":
    import sys
    run(eval_only="--eval-only" in sys.argv)
