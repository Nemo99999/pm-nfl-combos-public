"""Rolling pre-trade wallet scores with Empirical-Bayes shrinkage (no lookahead)."""
from __future__ import annotations

import numpy as np
import polars as pl

from src.research.halftime_copy import TRAIN_WEEKS, VAL_WEEKS
from src.research.halftime_copy.paths_util import HT_PROC, REPORTS, ensure_dirs
from src.research.halftime_copy.tag_trades import load_tagged


def _eb_roi(pnl: float, risk: float, prior_roi: float, prior_n: float) -> float:
    """Shrink observed ROI toward prior; prior_n is pseudo-risk dollars."""
    if risk <= 0 and prior_n <= 0:
        return prior_roi
    return (pnl + prior_roi * prior_n) / (risk + prior_n)


def attach_rolling_scores(fills: pl.DataFrame | None = None) -> pl.DataFrame:
    """For each fill, compute wallet scores using only strictly earlier fills."""
    f = load_tagged() if fills is None else fills
    settled = (
        f.filter(pl.col("side_settle").is_not_null(), pl.col("all_legs_resolved"))
        .sort("block_time")
        .with_row_index("rid")
    )
    # population priors from train weeks only (for reporting); per-fill scores use expanding history
    settled = settled.filter(pl.col("research_ht"))
    train = settled.filter(pl.col("week").is_in(TRAIN_WEEKS))
    prior_roi = float(train["maker_pnl"].sum() / train["maker_risk"].sum()) if train.height else 0.0
    prior_ht = train  # research universe is already HT
    prior_roi_ht = (
        float(prior_ht["maker_pnl"].sum() / prior_ht["maker_risk"].sum()) if prior_ht.height else prior_roi
    )
    PRIOR_N = 500.0  # dollars of pseudo-risk

    # Expanding per-maker aggregates via cumulative sums after a shift(1)
    parts = []
    for g in settled.partition_by("maker", maintain_order=True):
        g = g.sort("block_time")
        hist_pnl = g["maker_pnl"].cum_sum().shift(1).fill_null(0.0)
        hist_risk = g["maker_risk"].cum_sum().shift(1).fill_null(0.0)
        hist_n = np.arange(g.height, dtype=np.float64)
        ht = g["research_ht"].to_numpy().astype(bool)
        pnl = g["maker_pnl"].to_numpy()
        risk = g["maker_risk"].to_numpy()
        ht_pnl_c = np.cumsum(np.where(ht, pnl, 0.0))
        ht_risk_c = np.cumsum(np.where(ht, risk, 0.0))
        ht_n_c = np.cumsum(ht.astype(float))
        ht_pnl = np.concatenate([[0.0], ht_pnl_c[:-1]]) if g.height else np.array([])
        ht_risk = np.concatenate([[0.0], ht_risk_c[:-1]]) if g.height else np.array([])
        ht_n = np.concatenate([[0.0], ht_n_c[:-1]]) if g.height else np.array([])
        recent_pnl = np.zeros(g.height)
        recent_risk = np.zeros(g.height)
        for i in range(g.height):
            lo = max(0, i - 20)
            if i > lo:
                recent_pnl[i] = pnl[lo:i].sum()
                recent_risk[i] = risk[lo:i].sum()
        hp = np.array(hist_pnl.to_list(), dtype=float)
        hr = np.array(hist_risk.to_list(), dtype=float)
        roi = [_eb_roi(float(p), float(r), prior_roi, PRIOR_N) for p, r in zip(hp, hr)]
        roi_ht = [_eb_roi(float(p), float(r), prior_roi_ht, PRIOR_N) for p, r in zip(ht_pnl, ht_risk)]
        roi_recent = [_eb_roi(float(p), float(r), prior_roi, PRIOR_N / 5) for p, r in zip(recent_pnl, recent_risk)]
        radj = [
            _eb_roi(float(p), float(np.sqrt(max(r, 1.0))), 0.0, np.sqrt(PRIOR_N))
            for p, r in zip(hp, hr)
        ]
        parts.append(
            g.with_columns(
                pl.Series("hist_n", hist_n),
                pl.Series("hist_pnl", hp),
                pl.Series("hist_risk", hr),
                pl.Series("hist_ht_n", ht_n),
                pl.Series("hist_ht_pnl", ht_pnl),
                pl.Series("hist_ht_risk", ht_risk),
                pl.Series("score_pnl", hp),
                pl.Series("score_roi", roi),
                pl.Series("score_roi_ht", roi_ht),
                pl.Series("score_recent", roi_recent),
                pl.Series("score_radj", radj),
            )
        )
    out = pl.concat(parts).sort("block_time").with_columns(
        (
            0.40 * pl.col("score_roi_ht")
            + 0.25 * pl.col("score_roi")
            + 0.20 * pl.col("score_recent")
            + 0.15 * pl.col("score_radj")
        ).alias("score_composite")
    )
    ensure_dirs()
    out.write_parquet(HT_PROC / "maker_fills_scored.parquet")
    return out


def ranking_horse_race(scored: pl.DataFrame | None = None) -> pl.DataFrame:
    """On validation weeks, copy top wallets by each score using train-period ranking."""
    s = (
        pl.read_parquet(HT_PROC / "maker_fills_scored.parquet")
        if scored is None
        else scored
    )
    # freeze ranking from end of train: last score per maker in train weeks
    train = s.filter(pl.col("week").is_in(TRAIN_WEEKS), pl.col("research_ht"))
    last = (
        train.sort("block_time")
        .group_by("maker")
        .agg(
            pl.col("score_pnl").last(),
            pl.col("score_roi").last(),
            pl.col("score_roi_ht").last(),
            pl.col("score_recent").last(),
            pl.col("score_radj").last(),
            pl.col("score_composite").last(),
            pl.col("hist_n").last().alias("train_n"),
            pl.col("hist_ht_n").last().alias("train_ht_n"),
        )
        .filter(pl.col("train_ht_n") >= 3)
    )
    val = s.filter(pl.col("week").is_in(VAL_WEEKS), pl.col("research_ht"),
                   pl.col("side_settle").is_not_null(), pl.col("all_legs_resolved"))
    rows = []
    for name, col in [
        ("highest_pnl", "score_pnl"),
        ("highest_roi", "score_roi"),
        ("highest_ht_roi", "score_roi_ht"),
        ("best_recent", "score_recent"),
        ("risk_adjusted", "score_radj"),
        ("composite", "score_composite"),
    ]:
        top = last.sort(col, descending=True).head(10)["maker"]
        c = val.filter(pl.col("maker").is_in(top.implode())).with_columns(
            ((100 / pl.col("fill_px")) * pl.col("side_settle") - 100).alias("copy_pnl"),
            pl.lit(100.0).alias("copy_stake"),
        )
        if c.height == 0:
            rows.append({"ranker": name, "trades": 0, "roi": None})
            continue
        rows.append({
            "ranker": name,
            "trades": c.height,
            "wallets": c["maker"].n_unique(),
            "roi": c["copy_pnl"].sum() / c["copy_stake"].sum(),
            "pnl": c["copy_pnl"].sum(),
            "win_rate": (c["copy_pnl"] > 0).mean(),
        })
    out = pl.DataFrame(rows).sort("roi", descending=True, nulls_last=True)
    ensure_dirs()
    out.write_csv(REPORTS / "wallet_ranker_horse_race_val.csv")
    return out


def load_scored() -> pl.DataFrame:
    path = HT_PROC / "maker_fills_scored.parquet"
    if not path.exists():
        return attach_rolling_scores()
    return pl.read_parquet(path)


if __name__ == "__main__":
    s = attach_rolling_scores()
    print(ranking_horse_race(s))
