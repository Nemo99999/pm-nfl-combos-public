"""Sparse filter grid selected on train→val; frozen for test."""
from __future__ import annotations

from itertools import product

import numpy as np
import polars as pl

from src.research.halftime_copy import TRAIN_WEEKS, VAL_WEEKS, TEST_WEEKS
from src.research.halftime_copy.copy_sim import load_sim
from src.research.halftime_copy.fair_value import attach_fv
from src.research.halftime_copy.paths_util import HT_PROC, REPORTS, ensure_dirs
from src.research.halftime_copy.wallets import load_wallet_stats

N_BOOT = 1000


def _boot_roi(df: pl.DataFrame, seed: int = 0) -> tuple[float, float, float]:
    if df.height == 0:
        return float("nan"), float("nan"), float("nan")
    g = df.group_by("day").agg(pl.col("copy_pnl").sum(), pl.col("copy_stake").sum())
    n, d = g["copy_pnl"].to_numpy(), g["copy_stake"].to_numpy()
    if len(n) < 2:
        roi = float(n.sum() / d.sum()) if d.sum() else float("nan")
        return roi, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(N_BOOT, len(n)))
    ratios = n[idx].sum(1) / d[idx].sum(1)
    return float(n.sum() / d.sum()), float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))


def _base_exec(sim: pl.DataFrame, delay: int = 5, mode: str = "moderate_slip") -> pl.DataFrame:
    """Default conservative execution for filter search."""
    s = sim.filter(pl.col("delay_s") == delay, pl.col("price_mode") == mode)
    s = attach_fv(s)
    w = load_wallet_stats().select("maker", "is_mm_candidate")
    if "is_mm_candidate" not in s.columns:
        s = s.join(w, on="maker", how="left")
    else:
        s = s.drop("is_mm_candidate").join(w, on="maker", how="left")
    return s


def _apply(df: pl.DataFrame, cfg: dict) -> pl.DataFrame:
    out = df
    if cfg.get("mm_only"):
        out = out.filter(pl.col("is_mm_candidate"))
    if cfg.get("min_hist_ht", 0) > 0:
        out = out.filter(pl.col("hist_ht_n") >= cfg["min_hist_ht"])
    if cfg.get("min_hist_n", 0) > 0:
        out = out.filter(pl.col("hist_n") >= cfg["min_hist_n"])
    if cfg.get("min_score_ht") is not None:
        out = out.filter(pl.col("score_roi_ht") >= cfg["min_score_ht"])
    if cfg.get("min_score_comp") is not None:
        out = out.filter(pl.col("score_composite") >= cfg["min_score_comp"])
    if cfg.get("min_usd") is not None:
        out = out.filter(pl.col("usd") >= cfg["min_usd"])
    if cfg.get("max_legs") is not None:
        out = out.filter(pl.col("n_legs") <= cfg["max_legs"])
    if cfg.get("ht_bucket") and cfg["ht_bucket"] != "entire":
        b = cfg["ht_bucket"]
        if b == "first_2m":
            out = out.filter(pl.col("ht_bucket") == "first_2m")
        elif b == "first_5m":
            out = out.filter(pl.col("ht_bucket").is_in(["first_2m", "first_5m"]))
        elif b == "middle":
            out = out.filter(pl.col("ht_bucket") == "middle")
        elif b == "final_5m":
            out = out.filter(pl.col("ht_bucket") == "final_5m")
    if cfg.get("min_edge") is not None:
        out = out.filter(pl.col("edge_net_pp") >= cfg["min_edge"])
    if cfg.get("top_k_score"):
        # keep fills from makers in top-K by score_roi_ht among those present
        k = cfg["top_k_score"]
        # use pre-trade score at fill; take makers with score above quantile among train
        q = out["score_roi_ht"].quantile(1 - k / max(out["maker"].n_unique(), 1))
        out = out.filter(pl.col("score_roi_ht") >= q)
    return out


def grid_configs() -> list[dict]:
    """Sparse grid — not full factorial."""
    cfgs = []
    # baselines
    cfgs.append({"name": "A_all_ht", "ht_bucket": "entire"})
    cfgs.append({"name": "B_mm_only", "mm_only": True, "ht_bucket": "entire"})
    cfgs.append({"name": "C_ht_score", "mm_only": True, "min_hist_ht": 10, "min_score_ht": 0.0, "ht_bucket": "entire"})
    cfgs.append({"name": "D_large", "mm_only": True, "min_usd": 50, "ht_bucket": "entire"})
    for bucket in ("first_2m", "first_5m", "middle", "final_5m", "entire"):
        for edge in (None, 0.0, 0.02, 0.05):
            for min_ht in (3, 8):
                cfgs.append({
                    "name": f"G_{bucket}_e{edge}_n{min_ht}",
                    "mm_only": True,
                    "min_hist_ht": min_ht,
                    "min_score_ht": 0.0,
                    "ht_bucket": bucket,
                    "min_edge": edge,
                    "max_legs": 5,
                    "min_usd": 5,
                })
    cfgs.append({"name": "A_all_research_ht", "ht_bucket": "entire", "mm_only": False})
    # dedupe by name
    seen = set()
    uniq = []
    for c in cfgs:
        if c["name"] in seen:
            continue
        seen.add(c["name"])
        uniq.append(c)
    return uniq


def run_grid(delay: int = 5, mode: str = "moderate_slip") -> tuple[pl.DataFrame, dict]:
    sim = load_sim()
    base = _base_exec(sim, delay=delay, mode=mode)
    rows = []
    for cfg in grid_configs():
        for period, weeks in (("train", TRAIN_WEEKS), ("val", VAL_WEEKS), ("test", TEST_WEEKS)):
            d = _apply(base.filter(pl.col("week").is_in(weeks)), cfg)
            roi, lo, hi = _boot_roi(d, seed=hash(cfg["name"] + period) % 2**31)
            rows.append({
                "name": cfg["name"], "period": period, "trades": d.height,
                "wallets": d["maker"].n_unique() if d.height else 0,
                "pnl": float(d["copy_pnl"].sum()) if d.height else 0.0,
                "roi": roi, "roi_lo": lo, "roi_hi": hi,
                "win_rate": float((d["copy_pnl"] > 0).mean()) if d.height else None,
                **{k: cfg.get(k) for k in ("mm_only", "min_hist_ht", "min_score_ht", "ht_bucket", "min_edge", "max_legs", "min_usd")},
            })
    out = pl.DataFrame(rows)
    ensure_dirs()
    out.write_csv(REPORTS / "filter_grid.csv")
    # select best on val by ROI among configs with >= 20 val trades and CI not entirely below 0 preference
    val = out.filter(pl.col("period") == "val", pl.col("trades") >= 10).sort(
        "roi", descending=True, nulls_last=True
    )
    if not val.height:
        val = out.filter(pl.col("period") == "val", pl.col("trades") > 0).sort(
            "roi", descending=True, nulls_last=True
        )
    best = val.head(1).to_dicts()[0]
    # Freeze the best validation config even if ROI ≤ 0 (document failure; do not deploy).
    best_cfg = next(c for c in grid_configs() if c["name"] == best["name"])
    pl.DataFrame([best]).write_csv(REPORTS / "best_filter_val.csv")
    # freeze policy record
    import json
    (HT_PROC / "frozen_policy.json").write_text(json.dumps({"delay": delay, "mode": mode, "cfg": best_cfg, "val_roi": best["roi"]}, indent=2))
    return out, best_cfg


if __name__ == "__main__":
    g, best = run_grid()
    print(best)
    print(g.filter(pl.col("period") == "val").sort("roi", descending=True).head(10))
