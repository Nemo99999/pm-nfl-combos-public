"""Every copy rule, copying at the maker's size (Sunney, 2026-11-17): our copy is the maker's trade,
capped by what the later request had room for, so a rule's return is its pooled P&L / money at risk
(big fills count more), the return we would actually have made.

Grid (all permutations): sport x wallets (top 2/5/15 picked on selection weeks, rolling top 5, other
makers, every maker) x timing (pregame, pregame + stoppages) x maker stake (any, <$100, $100-500,
$500-1k, $1k+) x YES price (any, <10c, 10-30c, 30-60c, 60c+) x legs (any, 2, 3-4, 5-7, 8+).
Per period (selection: NFL 1-3 / NBA 1-2; test: NFL 4-9 / NBA 3+ before Nov 11; hold: the unseen
holdout days 2026-11-11..16, scored only after the holdout rules were frozen): copies, combos, money at risk,
P&L, pooled return with a 95% interval resampling game days, and concentration: share of the P&L
from the 5 largest fills and from the single biggest requester.
Two honest readings: the best rules in hindsight (test weeks), and the rules picked blind on the
selection weeks with their test-week result.
Outputs: reports/scenarios/leaderboard_sized.csv
Run: python -m src.research.scenarios.leaderboard_sized
"""
from __future__ import annotations

import itertools

import numpy as np
import polars as pl

from src.paths import ROOT
from src.research.break_copy.run import SPLITS
from src.research.scenarios.run import _groups, _signals, _universe

OUT = ROOT / "reports" / "scenarios"
TIMINGS = {"pregame": ["pregame"],
           "pregame + stoppages": ["pregame", "halftime", "q1_break", "q3_break", "two_min_h1", "two_min_h2", "timeout", "multi"]}
STAKE = {"any": None, "<$100": (0, 100), "$100-500": (100, 500), "$500-1k": (500, 1000), "$1k+": (1000, 1e18)}
PRICE = {"any": None, "<10c": (0, 0.10), "10-30c": (0.10, 0.30), "30-60c": (0.30, 0.60), "60c+": (0.60, 1.01)}
LEGS = {"any": None, "2": (2, 3), "3-4": (3, 5), "5-7": (5, 8), "8+": (8, 999)}
MIN_COPIES, MIN_COMBOS = 30, 20
HOLD = (np.datetime64("2026-11-11"), np.datetime64("2026-11-16"))   # holdout days (configs/holdout/holdout_2026-11-11_16.json)


def _stats(day: np.ndarray, pnl: np.ndarray, risk: np.ndarray, req: np.ndarray, rng) -> dict:
    n = len(pnl)
    if n == 0 or risk.sum() <= 0:
        return {"copies": n, "risk": 0.0, "pnl": 0.0, "ret": None, "lo": None, "hi": None, "top5_share": None, "top_req_share": None, "days": 0}
    u, inv = np.unique(day, return_inverse=True)
    P, R = np.bincount(inv, pnl), np.bincount(inv, risk)
    lo = hi = None
    if len(u) >= 3:
        idx = rng.integers(0, len(u), (1000, len(u)))
        den = R[idx].sum(1)
        v = P[idx].sum(1) / np.where(den > 0, den, np.nan)
        lo, hi = float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))
    tot = pnl.sum()
    big = np.argsort(-risk)[:5]
    ru, rinv = np.unique(req, return_inverse=True)
    rp = np.bincount(rinv, pnl)
    return {"copies": n, "risk": float(risk.sum()), "pnl": float(tot), "ret": float(tot / risk.sum()), "lo": lo, "hi": hi, "days": len(u),
            "top5_share": float(pnl[big].sum() / tot) if tot != 0 else None,
            "top_req_share": float(rp[np.argmax(np.abs(rp))] / tot) if tot != 0 else None}


def _rng_mask(col: np.ndarray, rng_):
    return np.ones(len(col), bool) if rng_ is None else (col >= rng_[0]) & (col < rng_[1])


def run() -> None:
    rng = np.random.default_rng(20261117)
    extra = pl.read_parquet(ROOT / "data" / "processed" / "combo_trades.parquet", columns=["tx_hash", "settlement_idx", "n_legs", "requester"])
    rows = []
    for sport in ("nfl", "nba"):
        train, test = SPLITS[sport]
        req, fills = _universe(sport)
        s = _signals(req, fills).join(extra, on=["tx_hash", "settlement_idx"], how="left")
        groups, _ = _groups(s, train, test)
        c = s.filter(pl.col("sec_shares") > 0)
        gm = {g: c.select(e.alias("m"))["m"].to_numpy() for g, e in groups.items()}
        c = c.with_columns(pl.col("day").cast(pl.Datetime("ms")).dt.date())
        a = {k: c[k].to_numpy() for k in ("risk", "maker_yes", "n_legs", "week", "day", "pnl_sec", "sec_risk", "requester", "label", "combo_condition_id")}
        per = {p: np.isin(a["week"], w) & (a["day"] < HOLD[0]) for p, w in (("sel", train), ("test", test))}
        per["hold"] = (a["day"] >= HOLD[0]) & (a["day"] <= HOLD[1])
        for (g, gmask), (t, labs), (sk, sv), (pk, pv), (lk, lv) in itertools.product(gm.items(), TIMINGS.items(), STAKE.items(), PRICE.items(), LEGS.items()):
            m = gmask & np.isin(a["label"], labs) & _rng_mask(a["risk"], sv) & _rng_mask(a["maker_yes"], pv) & _rng_mask(a["n_legs"], lv)
            row = {"id": f"{sport}|{g}|{t}|{sk}|{pk}|{lk}", "sport": sport, "wallets": g, "timing": t, "stake": sk, "price": pk, "legs": lk}
            for p, pm in per.items():
                mm = m & pm
                st = _stats(a["day"][mm], a["pnl_sec"][mm], a["sec_risk"][mm], a["requester"][mm], rng)
                st["combos"] = len(np.unique(a["combo_condition_id"][mm]))
                row |= {f"{p}_{k}": v for k, v in st.items()}
            rows.append(row)
        print(sport, "done", flush=True)
    out = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        ((pl.col("test_copies") >= MIN_COPIES) & (pl.col("test_combos") >= MIN_COMBOS)).alias("enough_test"),
        ((pl.col("sel_copies") >= MIN_COPIES) & (pl.col("sel_combos") >= MIN_COMBOS)).alias("enough_sel"),
        (pl.col("test_lo") > 0).fill_null(False).alias("clears_zero"),
        (pl.col("hold_copies") >= 10).alias("enough_hold"))
    out.write_csv(OUT / "leaderboard_sized.csv")
    print(out.height, "rules")


if __name__ == "__main__":
    run()
