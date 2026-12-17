"""Strategy variants A–G and ablation on the untouched test period."""
from __future__ import annotations

import json

import polars as pl

from src.research.halftime_copy import TEST_WEEKS, TRAIN_WEEKS
from src.research.halftime_copy.copy_sim import load_sim
from src.research.halftime_copy.filters import _apply, _base_exec, _boot_roi
from src.research.halftime_copy.paths_util import HT_PROC, REPORTS, ensure_dirs


VARIANTS = [
    {"name": "A_all_ht", "ht_bucket": "entire"},
    {"name": "B_profitable_mm", "mm_only": True, "min_hist_ht": 5, "min_score_ht": 0.0, "ht_bucket": "entire"},
    {"name": "C_ht_specific", "mm_only": True, "min_hist_ht": 8, "min_score_ht": 0.0, "ht_bucket": "entire"},
    {"name": "D_large_trades", "mm_only": True, "min_usd": 25, "ht_bucket": "entire"},
    {"name": "E_multi_agree", "mm_only": True, "min_hist_ht": 5, "ht_bucket": "entire", "multi_agree": True},
    {"name": "F_fv_confirm", "mm_only": True, "min_hist_ht": 5, "min_edge": 0.02, "ht_bucket": "entire"},
]


def _multi_agree(df: pl.DataFrame) -> pl.DataFrame:
    """Keep fills where ≥2 distinct strong makers took the same yes_sign on same combo settlement."""
    strong = df.filter(pl.col("score_roi_ht") >= 0.0, pl.col("hist_ht_n") >= 5)
    agree = (
        strong.group_by("tx_hash", "settlement_idx", "yes_sign")
        .agg(pl.col("maker").n_unique().alias("n_makers"))
        .filter(pl.col("n_makers") >= 2)
    )
    return df.join(agree.select("tx_hash", "settlement_idx", "yes_sign"), on=["tx_hash", "settlement_idx", "yes_sign"])


def run_variants(delay: int = 5, mode: str = "moderate_slip", frozen: dict | None = None) -> pl.DataFrame:
    base = _base_exec(load_sim(), delay=delay, mode=mode)
    test = base.filter(pl.col("week").is_in(TEST_WEEKS))
    rows = []
    variants = list(VARIANTS)
    if frozen:
        variants.append({"name": "G_frozen_best", **{k: v for k, v in frozen.items() if k != "name"}})
    for raw in variants:
        cfg = {k: v for k, v in raw.items() if k != "multi_agree"}
        multi = bool(raw.get("multi_agree"))
        d = _apply(test, cfg)
        if multi:
            d = _multi_agree(d)
        roi, lo, hi = _boot_roi(d)
        rows.append({
            "variant": cfg["name"],
            "trades": d.height,
            "wallets": d["maker"].n_unique() if d.height else 0,
            "pnl": float(d["copy_pnl"].sum()) if d.height else 0.0,
            "roi": roi,
            "roi_lo": lo,
            "roi_hi": hi,
            "win_rate": float((d["copy_pnl"] > 0).mean()) if d.height else None,
            "avg_pnl": float(d["copy_pnl"].mean()) if d.height else None,
        })
    out = pl.DataFrame(rows).sort("roi", descending=True, nulls_last=True)
    ensure_dirs()
    out.write_csv(REPORTS / "strategy_variants_test.csv")
    # ablation: start from G and drop one component
    if frozen:
        abl = []
        full = _apply(test, frozen)
        roi_f, lo_f, hi_f = _boot_roi(full)
        abl.append({"ablation": "full_G", "trades": full.height, "roi": roi_f, "roi_lo": lo_f, "roi_hi": hi_f})
        for drop in ("mm_only", "min_hist_ht", "min_score_ht", "min_edge", "max_legs", "min_usd", "ht_bucket"):
            c = dict(frozen)
            if drop not in c and drop != "ht_bucket":
                continue
            if drop == "ht_bucket":
                c["ht_bucket"] = "entire"
            elif drop == "mm_only":
                c["mm_only"] = False
            else:
                c[drop] = None if drop.startswith("min") or drop.startswith("max") else c.get(drop)
                if drop in c:
                    c.pop(drop, None)
                    if drop == "min_hist_ht":
                        c["min_hist_ht"] = 0
                    if drop == "min_score_ht":
                        c["min_score_ht"] = None
                    if drop == "min_edge":
                        c["min_edge"] = None
                    if drop == "max_legs":
                        c["max_legs"] = None
                    if drop == "min_usd":
                        c["min_usd"] = None
            d = _apply(test, c)
            roi, lo, hi = _boot_roi(d)
            abl.append({"ablation": f"drop_{drop}", "trades": d.height, "roi": roi, "roi_lo": lo, "roi_hi": hi})
        pl.DataFrame(abl).write_csv(REPORTS / "ablation_test.csv")
    return out


if __name__ == "__main__":
    pol = json.loads((HT_PROC / "frozen_policy.json").read_text())
    print(run_variants(pol["delay"], pol["mode"], pol["cfg"]))
