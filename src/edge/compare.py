"""Step 4: do our models beat Polymarket prices? Accuracy vs the mid and a paper taker.

Test period: 2026 weeks in `edge_quotes` (models fit on seasons <= 2025). Per market family
(moneyline, totals, each prop stat) and decision offset:
- Accuracy: log loss / Brier of the model and of the book mid, scored on one token per market
  (home team, Over, Yes) at identical decision points with both sides quoted; difference with a
  game-clustered bootstrap CI. Reliability tables for both.
- Paper taker: for each market and offset, buy the side whose model probability exceeds the
  all-in cost per share (average fill price walking the book for $bet + fee per share) by more
  than `margin`; P&L = shares x settlement - stake - fee. Swept over margins (reported, not
  tuned). ROI CIs resample games. Props are also split by ask depth.
- Control: logit(mid) + N(0, noise_sd) traded the same way must show no edge.
Outputs: reports/edge/{accuracy,calibration,taker_pnl}.csv, taker_trades.parquet, figures.
Run: python -m src.edge.compare [--source own]
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.edge.market_prep import REPORT
from src.eval.market_inventory import load_config
from src.paths import PROCESSED

YES = ["Over", "Yes"]


def family(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(pl.when(pl.col("family") == "props").then(pl.lit("prop:") + pl.col("market_type"))
                           .otherwise(pl.col("market_type")).alias("fam"))


def scoring_side(q: pl.DataFrame) -> pl.DataFrame:
    """One token per market: home team (moneyline), Over / Yes otherwise."""
    games = pl.read_parquet(PROCESSED / "nfl_games.parquet").select("game_id", "home_team")
    from src.paths import RAW
    teams = pl.read_parquet(RAW / "nflverse" / "teams.parquet").select("team_abbr", "team_nick").unique("team_abbr")
    q = q.join(games, on="game_id").join(teams, left_on="outcome", right_on="team_nick", how="left")
    keep = pl.when(pl.col("market_type") == "moneyline").then(pl.col("team_abbr") == pl.col("home_team")) \
        .otherwise(pl.col("outcome").is_in(YES))
    return q.filter(keep).drop("home_team", "team_abbr")


def _ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def cluster_boot(df: pl.DataFrame, num: str, den: str | None, reps: int, seed: int) -> tuple[float, float]:
    """95% percentile CI of sum(num) / sum(den) (den None: row count), resampling whole games."""
    agg = df.group_by("game_id").agg(pl.col(num).sum().alias("n"),
                                     (pl.col(den).sum() if den else pl.len().cast(pl.Float64)).alias("d"))
    n, d = agg["n"].to_numpy(), agg["d"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(reps, len(n)))
    vals = n[idx].sum(axis=1) / d[idx].sum(axis=1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def accuracy(q: pl.DataFrame, reps: int, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    s = family(scoring_side(q)).filter(pl.col("best_bid").is_not_null(), pl.col("best_ask").is_not_null(),
                                       pl.col("final_price").is_in([0.0, 1.0]))
    s = s.with_columns(pl.Series("ll_model", _ll(s["model_p"].to_numpy(), s["final_price"].to_numpy())),
                       pl.Series("ll_mid", _ll(s["mid"].to_numpy(), s["final_price"].to_numpy())))
    s = s.with_columns((pl.col("ll_model") - pl.col("ll_mid")).alias("ll_d"))
    rows, cal = [], []
    for (fam, off), g in s.group_by("fam", "offset_min"):
        lo, hi = cluster_boot(g, "ll_d", None, reps, seed) if g["game_id"].n_unique() >= 10 else (None, None)
        rows.append({"family": fam, "offset_min": off, "markets": g.height, "games": g["game_id"].n_unique(),
                     "ll_model": float(g["ll_model"].mean()), "ll_mid": float(g["ll_mid"].mean()),
                     "brier_model": float(((g["model_p"] - g["final_price"]) ** 2).mean()),
                     "brier_mid": float(((g["mid"] - g["final_price"]) ** 2).mean()),
                     "ll_diff": float(g["ll_d"].mean()), "ll_diff_lo": lo, "ll_diff_hi": hi})
        if off == 60:
            for name in ("model_p", "mid"):
                b = g.with_columns((pl.col(name) * 10).floor().clip(0, 9).alias("bin")).group_by("bin").agg(
                    pl.len().alias("n"), pl.col(name).mean().alias("mean_p"), pl.col("final_price").mean().alias("rate"))
                cal.append(b.with_columns(pl.lit(fam).alias("family"), pl.lit(name).alias("predictor")))
    return pl.DataFrame(rows).sort("family", "offset_min"), pl.concat(cal).sort("family", "predictor", "bin")


def trades(q: pl.DataFrame, prob_col: str, margin: float, bet: float) -> pl.DataFrame:
    """At most one buy per market x offset: the side with the largest edge above `margin`."""
    t = q.filter(pl.col("fill_price").is_not_null(), pl.col(prob_col).is_not_null()).with_columns(
        (pl.col("fill_price") + pl.col("fill_fee") / pl.col("fill_shares")).alias("cost_per_share"))
    t = t.with_columns((pl.col(prob_col) - pl.col("cost_per_share")).alias("edge")).filter(pl.col("edge") > margin)
    t = t.sort("edge", descending=True).group_by("condition_id", "offset_min").first()
    return t.with_columns(pl.lit(bet).alias("stake"),
                          (pl.col("fill_shares") * pl.col("final_price") - bet - pl.col("fill_fee")).alias("pnl"))


def taker(q: pl.DataFrame, cfg: dict) -> tuple[pl.DataFrame, pl.DataFrame]:
    bet, reps, seed = cfg["taker"]["bet_usd"], cfg["bootstrap"]["reps"], cfg["seed"]
    rng = np.random.default_rng(seed)
    mid = q["mid"].to_numpy()
    logit = np.log(np.clip(mid, 1e-4, 1 - 1e-4) / (1 - np.clip(mid, 1e-4, 1 - 1e-4)))
    noisy = 1 / (1 + np.exp(-(logit + rng.normal(0, cfg["naive_model"]["noise_sd"], len(mid)))))
    q = family(q).with_columns(pl.Series("naive_p", np.where(np.isnan(mid), np.nan, noisy)).fill_nan(None))
    edges = cfg["liquidity_buckets_usd"]
    q = q.with_columns(pl.col("ask_depth_usd").cut(edges, labels=[f"<{edges[0]}"] + [f"{a}-{b}" for a, b in zip(edges, edges[1:])]
                                                   + [f">={edges[-1]}"], left_closed=True).cast(pl.Utf8).alias("depth_bucket"))
    rows, all_trades = [], []
    for model in ("model_p", "naive_p"):
        for m in cfg["taker"]["margins"]:
            t = trades(q, model, m, bet).with_columns(pl.lit(model).alias("model"), pl.lit(m).alias("margin"))
            all_trades.append(t)
            groups = [("family", t.group_by("fam", "offset_min"))]
            if model == "model_p":
                groups.append(("depth", t.filter(pl.col("family") == "props").group_by("fam", "depth_bucket")))
            for kind, gb in groups:
                for key, g in gb:
                    lo, hi = cluster_boot(g, "pnl", "stake", reps, seed) if g["game_id"].n_unique() >= 10 else (None, None)
                    rows.append({"model": model, "margin": m, "family": key[0], "split": kind,
                                 "offset_or_depth": str(key[1]), "trades": g.height, "games": g["game_id"].n_unique(),
                                 "players": g["gsis_id"].n_unique() if key[0].startswith("prop") else None,
                                 "stake": float(g["stake"].sum()), "pnl": float(g["pnl"].sum()),
                                 "roi": float(g["pnl"].sum() / g["stake"].sum()),
                                 "roi_lo": lo, "roi_hi": hi, "win_rate": float(g["final_price"].mean()),
                                 "mean_edge": float(g["edge"].mean()), "fees": float(g["fill_fee"].sum())})
    return pl.DataFrame(rows), pl.concat(all_trades, how="diagonal_relaxed")


def run(source: str = "archive") -> None:
    """source "archive": PendulumFlow books (edge_quotes); "own": our snapshots (edge_quotes_own,
    outputs under reports/edge/own/)."""
    cfg = load_config()
    q = pl.read_parquet(PROCESSED / ("edge_quotes.parquet" if source == "archive" else "edge_quotes_own.parquet"))
    out = REPORT if source == "archive" else REPORT / "own"
    out.mkdir(parents=True, exist_ok=True)
    # honour the Step 0 mode decision: props only in Mode A, game lines only if ON
    import json
    from src.eval.market_inventory import REPORT as INV
    mode = json.loads((INV / "mode_decision.json").read_text())
    if mode["props_mode"] != "A":
        q = q.filter(pl.col("family") != "props")
    if mode["game_level_comparison"] != "on":
        q = q.filter(pl.col("family") == "props")
    acc, cal = accuracy(q, cfg["bootstrap"]["reps"], cfg["seed"])
    acc.write_csv(out / "accuracy.csv")
    cal.write_csv(out / "calibration.csv")
    pnl, tr = taker(q, cfg)
    pnl.write_csv(out / "taker_pnl.csv")
    tr.write_parquet(out / "taker_trades.parquet")
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_width_chars(200)
    print(acc.filter(pl.col("offset_min") == 60))
    print(pnl.filter(pl.col("split") == "family", pl.col("offset_or_depth") == "60",
                     pl.col("margin").is_in([0.0, 0.02, 0.05])).sort("family", "model", "margin")
          .select("family", "model", "margin", "trades", "games", "roi", "roi_lo", "roi_hi", "pnl"))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["archive", "own"], default="archive")
    run(ap.parse_args().source)
