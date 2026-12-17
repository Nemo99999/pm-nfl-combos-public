"""Every copy-trading scenario on one grid, for the results dashboard.

Universe: single-sport combos (NFL or NBA), requester buys YES, settled, every leg's game dated,
last leg starting within MAX_DAYS of the request (as Vijay's policy). Each request is labelled by
when it was placed (src/research/break_copy: pregame, halftime, quarter break, two-minute warning,
timeout, live).

A signal = one maker fill: maker sells YES at P for S shares (risk = S x (1-P)).
Fill rules:
  assume     we sell the same S shares at P (upper bound: always quoted and chosen)
  secondary  only if a later filled request on the same combo exists (first one after the signal,
             any time, among requests whose label is idle, or any label for live signals) and a
             quote of P would have displaced makers who sold YES above P (shadow rule A, as
             src/research/pregame_copy/secondary_fills.py); we get those shares, capped at the
             later request's size.
P&L at settlement: shares x (P - YES settlement); makers pay no fee.
Wallet groups (picked on the TRAIN weeks' idle fills with Vijay's rule: >= 5 fills, MM-ish
activity, ROI > 0, ranked by P&L): top 2, top 5, top 15, other makers (all but the top 15), every
maker; rolling top 5 = the same rule re-applied each week on the previous 5 weeks (test weeks only).
Trade size = the copied maker's risk on the signal (S x (1-P)): <$100, $100-500, $500-1000, >=$1000.
Two returns per scenario:
  roi_cap   pooled P&L / pooled risk (big trades weigh more), 95% CI resampling days
  flat100   P&L if we put $100 at risk on every copied fill (each copy weighs the same)
NFL train = weeks 1-3, test = 4-9. NBA weeks from 2026-10-20, train = 1-2, test = 3+.
Bankroll paths: $1,000, stake f x equity at week start per copied fill, new risk per week capped at
20% of week-start equity (Vijay's hard-weekly rule), held to settlement.
Outputs: reports/scenarios/{summary,weekly,bankroll}.csv
Run: python -m src.research.scenarios.run
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.paths import PROCESSED, ROOT
from src.research.break_copy.run import KEY, SPLITS, settlements
from src.research.pregame_copy.assume_fill import _successful_makers

OUT = ROOT / "reports" / "scenarios"
MAX_DAYS = 14
SEED = 20261112
SIZES = [("all", 0, 1e18), ("<$100", 0, 100), ("$100-500", 100, 500), ("$500-1000", 500, 1000), (">=$1000", 1000, 1e18)]
WINDOW_GROUPS = {
    "all idle": ["pregame", "halftime", "q1_break", "q3_break", "two_min_h1", "two_min_h2", "timeout", "multi"],
    "pregame": ["pregame"], "halftime": ["halftime"], "quarter breaks": ["q1_break", "q3_break"],
    "two-minute warnings": ["two_min_h1", "two_min_h2"], "timeouts": ["timeout"],
    "any stoppage": ["halftime", "q1_break", "q3_break", "two_min_h1", "two_min_h2", "timeout", "multi"],
    "live play": ["live"],
}


def _universe(sport: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    tr = pl.read_parquet(PROCESSED / "combo_trades.parquet").filter(
        pl.col("requester_outcome") == 0, pl.col("yes_settlement").is_not_null(), pl.col("all_legs_resolved"))
    lab = settlements(sport, with_last_start=True)
    req = (tr.join(lab, on=KEY)
           .filter((pl.col("last_start") - pl.col("block_time")).dt.total_days() <= MAX_DAYS)
           .select(*KEY, "combo_condition_id", "block_time", "week", "label", "shares", "yes_settlement", "last_start"))
    fills = (pl.read_parquet(PROCESSED / "chain" / "combo_fills.parquet").filter(~pl.col("is_taker_side"))
             .join(req.select(KEY), on=KEY)
             .select(*KEY, "maker", pl.col("shares").alias("fill_shares"), (1 - pl.col("price")).alias("maker_yes")))
    return req, fills


def _signals(req: pl.DataFrame, fills: pl.DataFrame) -> pl.DataFrame:
    """Every maker fill with its assume-fill and secondary-fill outcome."""
    s = fills.join(req, on=KEY).with_columns(
        (pl.col("fill_shares") * (1 - pl.col("maker_yes"))).alias("risk"),
        (pl.col("fill_shares") * (pl.col("maker_yes") - pl.col("yes_settlement"))).alias("pnl_assume"))
    s = s.with_row_index("sig")
    # first later request on the same combo (idle-only for idle signals, any for live ones)
    later = req.select(pl.col("tx_hash").alias("l_tx"), pl.col("settlement_idx").alias("l_idx"), "combo_condition_id",
                       pl.col("block_time").alias("l_time"), pl.col("shares").alias("l_shares"), pl.col("label").alias("l_label"))
    parts = []
    for live in (False, True):
        sg = s.filter((pl.col("label") == "live") == live).sort("block_time")
        lt = (later if live else later.filter(pl.col("l_label") != "live")).sort("l_time")
        j = sg.join_asof(lt, left_on="block_time", right_on="l_time", by="combo_condition_id", strategy="forward",
                         allow_exact_matches=False)
        parts.append(j)
    s = pl.concat(parts)
    stack = fills.select(pl.col("tx_hash").alias("l_tx"), pl.col("settlement_idx").alias("l_idx"),
                         pl.col("maker_yes").alias("o_yes"), pl.col("fill_shares").alias("o_shares"))
    won = (s.filter(pl.col("l_tx").is_not_null()).select("sig", "l_tx", "l_idx", "maker_yes")
           .join(stack, on=["l_tx", "l_idx"]).filter(pl.col("o_yes") > pl.col("maker_yes"))
           .group_by("sig").agg(pl.col("o_shares").sum().alias("displaced")))
    s = s.join(won, on="sig", how="left").with_columns(
        pl.min_horizontal(pl.col("displaced").fill_null(0), pl.col("l_shares").fill_null(0)).alias("sec_shares"),
        pl.col("l_tx").is_not_null().alias("had_later"))
    return s.with_columns(
        (pl.col("sec_shares") * (1 - pl.col("maker_yes"))).alias("sec_risk"),
        (pl.col("sec_shares") * (pl.col("maker_yes") - pl.col("yes_settlement"))).alias("pnl_sec"),
        ((pl.col("maker_yes") - pl.col("yes_settlement")) / (1 - pl.col("maker_yes"))).alias("ret_per_risk"),
        pl.col("block_time").dt.date().alias("day"))


def _maker_stats(s: pl.DataFrame, weeks: list[int]) -> pl.DataFrame:
    d = s.filter(pl.col("week").is_in(weeks), pl.col("label") != "live")
    return (d.group_by("maker").agg(pl.len().alias("n_fills"), pl.col("pnl_assume").sum().alias("pnl"),
                                    pl.col("risk").sum().alias("capital"), pl.col("week").n_unique().alias("n_weeks"))
            .with_columns((pl.col("pnl") / pl.col("capital")).alias("roi"),
                          ((pl.col("n_fills") >= 10) & (pl.col("n_weeks") >= 2)).alias("is_mm_candidate")))


def _groups(s: pl.DataFrame, train: list[int], test: list[int]) -> dict[str, pl.Expr]:
    picked = _successful_makers(_maker_stats(s, train))
    rolling = []
    for w in test:
        top = _successful_makers(_maker_stats(s, list(range(max(1, w - 5), w))))[:5]
        rolling.append(pl.lit(w) == pl.col("week") if not top else (pl.col("week") == w) & pl.col("maker").is_in(top))
    roll = pl.any_horizontal(rolling) if rolling else pl.lit(False)
    return {"top 2": pl.col("maker").is_in(picked[:2]), "top 5": pl.col("maker").is_in(picked[:5]),
            "top 15": pl.col("maker").is_in(picked[:15]), "rolling top 5": roll,
            "other makers": ~pl.col("maker").is_in(picked[:15]), "every maker": pl.lit(True)}, picked


def _boot(day: np.ndarray, pnl: np.ndarray, risk: np.ndarray, rng) -> tuple[float, float]:
    if len(pnl) == 0:
        return float("nan"), float("nan")
    uniq, inv = np.unique(day, return_inverse=True)
    P, R = np.bincount(inv, pnl), np.bincount(inv, risk)
    if len(uniq) < 3 or R.sum() <= 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(uniq), (1000, len(uniq)))
    den = R[idx].sum(1)
    v = np.where(den > 0, P[idx].sum(1) / np.where(den > 0, den, 1), np.nan)
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def _bankroll(d: pl.DataFrame, weeks: list[int], f: float, cap: float = 0.20, start: float = 1000.0) -> list[dict]:
    eq, out = start, []
    for w in weeks:
        x = d.filter(pl.col("week") == w).sort("block_time")
        stake, budget, pnl, n = f * eq, cap * eq, 0.0, 0
        for r in x["ret_per_risk"].to_list():
            if budget < stake - 1e-9 or eq <= 0:
                break
            budget -= stake
            pnl += stake * r
            n += 1
        eq += pnl
        out.append({"week": w, "equity": round(eq, 2), "trades": n, "pnl": round(pnl, 2)})
    return out


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    summ, weekly, bank, picks = [], [], [], []
    for sport in ("nfl", "nba"):
        train, test = SPLITS[sport]
        req, fills = _universe(sport)
        s = _signals(req, fills)
        weeks = sorted(w for w in s["week"].unique().to_list() if w is not None and w <= max(test))
        groups, picked = _groups(s, train, test)
        picks += [{"sport": sport, "rank": i + 1, "maker": m} for i, m in enumerate(picked[:15])]
        print(f"{sport}: {req.height:,} requests, {s.height:,} maker fills, {len(picked)} picked; weeks {weeks}", flush=True)
        for gname, gexpr in groups.items():
            sg = s.filter(gexpr)
            for wname, labels in WINDOW_GROUPS.items():
                sw = sg.filter(pl.col("label").is_in(labels))
                if sw.height == 0:
                    continue
                for zname, lo, hi in SIZES:
                    sz = sw.filter(pl.col("risk") >= lo, pl.col("risk") < hi)
                    if sz.height == 0:
                        continue
                    for mode in ("assume", "secondary"):
                        if mode == "assume":
                            d = sz.with_columns(pl.col("pnl_assume").alias("pnl"), pl.col("risk").alias("cap"))
                        else:
                            d = sz.filter(pl.col("sec_shares") > 0).with_columns(pl.col("pnl_sec").alias("pnl"), pl.col("sec_risk").alias("cap"))
                        sid = f"{sport}|{gname}|{mode}|{wname}|{zname}"
                        for pname, pw in (("selection", train), ("test", test)):
                            x = d.filter(pl.col("week").is_in(pw))
                            sig_n = sz.filter(pl.col("week").is_in(pw)).height
                            if pname == "selection" and gname == "rolling top 5":
                                continue
                            lo_, hi_ = _boot(x["day"].to_numpy(), x["pnl"].to_numpy(), x["cap"].to_numpy(), rng)
                            cap_sum = float(x["cap"].sum()) if x.height else 0.0
                            summ.append({"id": sid, "sport": sport, "wallets": gname, "fill": mode, "timing": wname, "size": zname,
                                         "period": pname, "signals": sig_n, "copies": x.height, "fill_rate": (x.height / sig_n) if sig_n else None,
                                         "wallets_n": x["maker"].n_unique() if x.height else 0, "days": x["day"].n_unique() if x.height else 0,
                                         "pnl": round(float(x["pnl"].sum()), 2) if x.height else 0.0, "risk": round(cap_sum, 2),
                                         "roi_cap": (float(x["pnl"].sum()) / cap_sum) if cap_sum > 0 else None, "roi_lo": lo_, "roi_hi": hi_,
                                         "flat100": round(100 * float(x["ret_per_risk"].sum()), 2) if x.height else 0.0,
                                         "flat_roi": float(x["ret_per_risk"].mean()) if x.height else None})
                        wk = d.group_by("week").agg(pl.len().alias("copies"), pl.col("pnl").sum(), pl.col("cap").sum().alias("risk"),
                                                    (100 * pl.col("ret_per_risk").sum()).alias("flat100"))
                        for w in weeks:
                            r = wk.filter(pl.col("week") == w)
                            row = r.row(0, named=True) if r.height else {"copies": 0, "pnl": 0.0, "risk": 0.0, "flat100": 0.0}
                            if gname == "rolling top 5" and w not in test:
                                continue
                            weekly.append({"id": sid, "week": w, "period": "selection" if w in train else "test",
                                           "copies": row["copies"], "pnl": round(row["pnl"], 2), "risk": round(row["risk"], 2),
                                           "flat100": round(row["flat100"], 2)})
                        if wname == "all idle" and zname == "all":
                            for f in (0.01, 0.05):
                                for p in _bankroll(d, [w for w in weeks if w in test], f):
                                    bank.append({"sport": sport, "wallets": gname, "fill": mode, "stake": f"{int(f * 100)}% per copy", **p})
    pl.DataFrame(summ).with_columns(pl.col("roi_cap", "roi_lo", "roi_hi", "fill_rate", "flat_roi").round(4)).write_csv(OUT / "summary.csv")
    pl.DataFrame(weekly).write_csv(OUT / "weekly.csv")
    pl.DataFrame(bank).write_csv(OUT / "bankroll.csv")
    pl.DataFrame(picks).write_csv(OUT / "picked.csv")
    print(f"scenarios: {len(summ)} rows; weekly {len(weekly)}; bankroll {len(bank)}")


if __name__ == "__main__":
    run()
