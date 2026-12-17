"""Copy every maker trade with >= MIN_RISK at risk (no wallet picking), real fills only, and compare
sizing rules for a $10,000 bankroll.

Universe and fill rule as src/research/scenarios/run.py: single-sport combos, requester buys YES,
settled, legs all pregame or at halftime (user's choice), last leg within 14 days. A signal is a
maker fill whose risk S x (1 - P) >= MIN_RISK; we sell YES at the maker's price P only if a later
request on the same combo would have taken our quote (secondary fill), and never for more money at
risk than that request had room for (sec_risk). No wallet is picked, so every week is out of sample
(only the $1,000 threshold was chosen by looking at data, by Vijay).

Sizing rules (stake = money at risk on one copy, as a share of equity at the start of the week; new
risk per week capped at WEEK_CAP of week-start equity; copies taken in time order; held to settlement):
  flat_0.25 / flat_0.5 / flat_1   fixed 0.25% / 0.5% / 1%
  linear     0.25% x (maker risk / $1,000), at most 2%   (scale up with the trade's size)
  sqrt       0.25% x sqrt(maker risk / $1,000), at most 1.5%
  log        0.25% x (1 + log2(maker risk / $1,000)), at most 1.5%
  mirror     5% of the maker's own risk, at most 2%       (copy a slice of the maker)
  inverse    0.5% x ($1,000 / maker risk), at least 0.1%  (bigger trades get less)
  odds_tilt  0.5% x 2(1 - P) ... i.e. less on lottery sells (P near 0), at most 1%
  share_week 0.1 x (this trade's risk / the maker's total risk in the previous 7 days), at most 2%
             (conviction: how much of the maker's recent money this one trade is)
  rel_size   0.5% x (this trade's risk / the maker's median trade risk before it), 0.1% to 2%
Outputs: reports/scenarios/big_trades_{paths,summary}.csv ($1,000), big_trades_<min>_{paths,summary}.csv otherwise
Run: python -m src.research.scenarios.big_trades [min_risk, default 1000]
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl

from src.paths import ROOT
from src.research.scenarios.run import _signals, _universe

OUT = ROOT / "reports" / "scenarios"
MIN_RISK = 1000.0
START = 10_000.0
WEEK_CAP = 0.20
RULES = {
    "flat_0.25": lambda r, p: 0.0025,
    "flat_0.5": lambda r, p: 0.005,
    "flat_1": lambda r, p: 0.01,
    "linear": lambda r, p: min(0.02, 0.0025 * r / 1000),
    "sqrt": lambda r, p: min(0.015, 0.0025 * math.sqrt(r / 1000)),
    "log": lambda r, p: min(0.015, 0.0025 * (1 + math.log2(r / 1000))),
    "mirror": lambda r, p: None,   # 5% of the maker's risk, capped below
    "share_week": "share_week",
    "rel_size": "rel_size",
    "inverse": lambda r, p: max(0.001, 0.005 * 1000 / r),
    "odds_tilt": lambda r, p: min(0.01, 0.005 * 2 * (1 - p) if p >= 0.5 else 0.005 * 2 * p),
}


def _maker_history(s: pl.DataFrame) -> pl.DataFrame:
    """Per fill, from the same maker's earlier fills only: risk in the previous 7 days and median risk."""
    h = s.select("sig", "maker", "block_time", "risk").sort("maker", "block_time")
    h = h.with_columns(pl.col("risk").cum_sum().over("maker").alias("cum"))
    lag = h.select("maker", (pl.col("block_time") + pl.duration(days=7)).alias("t7"), pl.col("cum").alias("cum7")).sort("t7")
    h = h.sort("block_time").join_asof(lag, left_on="block_time", right_on="t7", by="maker", strategy="backward")
    h = h.with_columns((pl.col("cum") - pl.col("risk") - pl.col("cum7").fill_null(0)).alias("prior7"))
    med = []
    for _, g in h.sort("block_time").group_by("maker", maintain_order=True):
        r = g["risk"].to_numpy()
        med += [(sig, float(np.median(r[:i])) if i else None) for i, sig in enumerate(g["sig"].to_list())]
    return h.select("sig", "prior7").join(pl.DataFrame(med, schema=["sig", "prior_median"], orient="row"), on="sig")


def copies(sport: str, min_risk: float = MIN_RISK) -> pl.DataFrame:
    req, fills = _universe(sport)
    s = _signals(req, fills)
    s = s.join(_maker_history(s), on="sig", how="left")
    return (s.filter(pl.col("label").is_in(["pregame", "halftime"]), pl.col("risk") >= min_risk)
            .with_columns(pl.col("sec_shares") > 0).rename({"sec_shares": "filled"})
            .with_columns((pl.col("risk") / (pl.col("prior7") + pl.col("risk"))).alias("share_week"),
                          (pl.col("risk") / pl.col("prior_median")).alias("rel_size"))
            .select("week", "block_time", "maker", "label", "maker_yes", "risk", "filled", "sec_risk", "yes_settlement",
                    "ret_per_risk", "share_week", "rel_size"))


def simulate(c: pl.DataFrame, rule: str) -> tuple[list[dict], dict]:
    eq, peak, mdd, path, n, staked, wins = START, START, 0.0, [], 0, 0.0, 0
    for w in sorted(c["week"].unique().to_list()):
        x = c.filter(pl.col("week") == w, pl.col("filled")).sort("block_time")
        budget, pnl = WEEK_CAP * eq, 0.0
        for r in x.iter_rows(named=True):
            spec = RULES[rule]
            if spec == "share_week":
                f = min(0.02, 0.1 * r["share_week"])
            elif spec == "rel_size":
                f = 0.005 if r["rel_size"] is None else min(0.02, max(0.001, 0.005 * r["rel_size"]))
            else:
                f = spec(r["risk"], r["maker_yes"])
            stake = min(0.02 * eq, 0.05 * r["risk"]) if f is None else f * eq
            stake = min(stake, r["sec_risk"], budget)    # never more than the later request had room for
            if stake <= 0:
                continue
            budget -= stake
            pnl += stake * r["ret_per_risk"]
            n += 1; staked += stake; wins += r["ret_per_risk"] > 0
        eq += pnl
        peak = max(peak, eq); mdd = max(mdd, (peak - eq) / peak)
        path.append({"week": w, "equity": round(eq, 2), "pnl": round(pnl, 2)})
    return path, {"final": round(eq, 2), "return": eq / START - 1, "max_drawdown": mdd, "copies": n,
                  "staked": round(staked, 2), "win_rate": wins / n if n else None}


def run(min_risk: float = MIN_RISK) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths, summ = [], []
    tag = "" if min_risk == MIN_RISK else f"_{int(min_risk)}"
    for sport in ("nfl", "nba"):
        c = copies(sport, min_risk)
        filled = c.filter(pl.col("filled"))
        print(f"{sport}: {c.height} signals >= ${min_risk:,.0f} (pregame/halftime), {filled.height} real fills "
              f"({filled.height / max(c.height, 1):.0%}); median P {filled['maker_yes'].median() if filled.height else float('nan'):.3f}; "
              f"fills won {float((filled['ret_per_risk'] > 0).mean()) if filled.height else float('nan'):.0%}")
        for rule in RULES:
            p, s = simulate(c, rule)
            paths += [{"sport": sport, "rule": rule, **x} for x in p]
            summ.append({"sport": sport, "rule": rule, **s})
    pl.DataFrame(paths).write_csv(OUT / f"big_trades{tag}_paths.csv")
    out = pl.DataFrame(summ).with_columns(pl.col("return", "max_drawdown", "win_rate").round(4))
    out.write_csv(OUT / f"big_trades{tag}_summary.csv")
    pl.Config.set_tbl_rows(30); pl.Config.set_tbl_width_chars(200)
    print(out)


if __name__ == "__main__":
    import sys
    run(float(sys.argv[1]) if len(sys.argv) > 1 else MIN_RISK)
