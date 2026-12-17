"""Compete as a market maker on halftime RFQs (not chase-after-fill).

Ideal test we want: post quotes like successful HT makers; get filled when requesters
accept us; earn maker economics.

Data limit: combo RFQ *quotes* are unobserved. Proxy (same as docs/shadow_maker.md):
  - On each observed HT RFQ with a filled maker stack, we post a YES sell price `quote`.
  - Rule A: we displace every observed maker fill whose YES price is worse for the
    requester than ours; fill those shares at our quote; pay no maker fee.
  - Unfilled RFQs / lost quotes remain invisible → volume is a lower bound.

Variants
  1) fv_spread: quote = indep_fv + spread (classic shadow maker, HT-only)
  2) imitate_top_mm: spread = train median (maker_yes - indep_fv) of top HT MMs
  3) only_when_top_mm_present: (1) but only RFQs where a train-top MM also filled

Splits: train W1-3 choose spread / top MMs; val W4-5 inspect; test W6-8 report once.

Run: python -m src.research.halftime_copy.compete_mm
"""
from __future__ import annotations

import json

import numpy as np
import polars as pl

from src.backtest.shadow_maker import Spread, apply_caps, boot_ci, simulate, summarize
from src.paths import PROCESSED
from src.research.halftime_copy import TEST_WEEKS, TRAIN_WEEKS, VAL_WEEKS
from src.research.halftime_copy.halftime import load_intervals
from src.research.halftime_copy.paths_util import HT_PROC, REPORTS, ensure_dirs
from src.research.halftime_copy.wallets import load_wallet_stats

KEY = ["tx_hash", "settlement_idx"]
HOLD_HOURS = 4
CAPS = {"per_request": 50.0, "per_game": 100.0}  # scaled to ~$500 bankroll research
SPREADS = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05]


def _ht_rfqs() -> tuple[pl.DataFrame, pl.DataFrame]:
    """All-NFL requester-YES RFQs whose block_time falls in a confident HT window for ≥1 leg."""
    trades = pl.read_parquet(PROCESSED / "combo_trades.parquet")
    legs = pl.read_parquet(PROCESSED / "combo_trade_legs.parquet").select(
        *KEY, "block_time", "game_id", "kickoff_utc"
    )
    ht = load_intervals().filter(pl.col("ht_confident")).select(
        "game_id", "week", "ht_start", "ht_end"
    )
    hit = (
        legs.join(ht, on="game_id", how="inner")
        .filter(pl.col("block_time") >= pl.col("ht_start"), pl.col("block_time") < pl.col("ht_end"))
        .group_by(KEY)
        .agg(
            pl.col("week").max(),
            pl.col("kickoff_utc").max().alias("last_kickoff"),
            pl.col("game_id").drop_nulls().unique().alias("game_ids"),
            pl.len().alias("n_ht_legs"),
        )
    )
    req = (
        trades.join(hit, on=KEY, how="inner")
        .filter(
            pl.col("nfl_class") == "all_nfl",
            pl.col("requester_outcome") == 0,
            pl.col("indep_fv").is_not_null(),
            pl.col("yes_settlement").is_not_null(),
            pl.col("all_legs_resolved"),
        )
        .select(
            *KEY, "block_time", "week", "last_kickoff", "game_ids", "n_legs", "same_game",
            "shares", "yes_price", pl.col("indep_fv").alias("fv"), "yes_settlement",
        )
    )
    fills = (
        pl.read_parquet(PROCESSED / "chain" / "combo_fills.parquet")
        .filter(~pl.col("is_taker_side"))
        .join(req.select(KEY), on=KEY)
        .select(
            *KEY, "maker",
            pl.col("shares").alias("fill_shares"),
            (1 - pl.col("price")).alias("maker_yes"),
        )
    )
    return req, fills


def _top_mms(train_fills: pl.DataFrame, n: int = 10) -> list[str]:
    """Top HT makers on train by settlement-implied maker PnL using joined req settlements."""
    # Approximate maker side PnL needs settlement; use wallet_stats research HT ranking if present
    w = load_wallet_stats().filter(pl.col("is_mm_candidate"), pl.col("n_fills") >= 5)
    if w.height == 0:
        w = load_wallet_stats().filter(pl.col("n_fills") >= 5)
    return (
        w.sort("pnl_ht", descending=True, nulls_last=True)
        .head(n)["maker"]
        .to_list()
    )


def _imitate_spread(req: pl.DataFrame, fills: pl.DataFrame, top: list[str]) -> float:
    """Train median of (maker_yes - fv) for top MM fills → additive spread to imitate them."""
    f = (
        fills.filter(pl.col("maker").is_in(top))
        .join(req.filter(pl.col("week").is_in(TRAIN_WEEKS)).select(*KEY, "fv"), on=KEY)
        .with_columns((pl.col("maker_yes") - pl.col("fv")).alias("edge"))
    )
    if f.height == 0:
        return 0.01
    return float(f["edge"].median())


def _run_grid(req: pl.DataFrame, fills: pl.DataFrame, label: str) -> pl.DataFrame:
    rows = []
    for s in SPREADS:
        sp = Spread("additive", s)
        res = simulate(req, fills, sp, rule="A", min_improvement=0.0)
        res = apply_caps(res, CAPS["per_request"], CAPS["per_game"], HOLD_HOURS)
        for split, weeks in (("train", TRAIN_WEEKS), ("val", VAL_WEEKS), ("test", TEST_WEEKS)):
            part = res.filter(pl.col("week").is_in(weeks))
            summ = summarize(part, HOLD_HOURS)
            lo, hi = boot_ci(part) if part.height else (float("nan"), float("nan"))
            rows.append({
                "variant": label, "split": split, "spread": sp.label,
                **summ, "roi_ci_lo": lo, "roi_ci_hi": hi,
            })
    return pl.DataFrame(rows)


def run() -> None:
    ensure_dirs()
    req, fills = _ht_rfqs()
    print(f"HT RFQs={req.height} maker_fills={fills.height} "
          f"weeks={sorted(req['week'].unique().to_list())}")

    top = _top_mms(fills)
    imitate = _imitate_spread(req, fills, top)
    print(f"top MMs={len(top)} imitate_spread={imitate:.4f}")

    grids = []
    # 1) classic FV + spread grid on all HT RFQs
    grids.append(_run_grid(req, fills, "fv_spread_all_ht"))

    # 2) single imitate spread on all HT RFQs
    sp = Spread("additive", max(imitate, 0.0))
    res = apply_caps(
        simulate(req, fills, sp, "A", 0.0),
        CAPS["per_request"], CAPS["per_game"], HOLD_HOURS,
    )
    for split, weeks in (("train", TRAIN_WEEKS), ("val", VAL_WEEKS), ("test", TEST_WEEKS)):
        part = res.filter(pl.col("week").is_in(weeks))
        summ = summarize(part, HOLD_HOURS)
        lo, hi = boot_ci(part) if part.height else (float("nan"), float("nan"))
        grids.append(pl.DataFrame([{
            "variant": "imitate_top_mm", "split": split, "spread": sp.label,
            **summ, "roi_ci_lo": lo, "roi_ci_hi": hi,
        }]))

    # 3) only RFQs where a top MM filled
    top_keys = fills.filter(pl.col("maker").is_in(top)).select(KEY).unique()
    req3 = req.join(top_keys, on=KEY)
    fills3 = fills.join(req3.select(KEY), on=KEY)
    grids.append(_run_grid(req3, fills3, "fv_spread_when_top_mm_present"))

    out = pl.concat(grids, how="diagonal_relaxed")
    out.write_csv(REPORTS / "compete_mm_grid.csv")

    # Choose spread on train for fv_spread variants; report val+test
    chosen = []
    for variant in ("fv_spread_all_ht", "fv_spread_when_top_mm_present"):
        train = out.filter(pl.col("variant") == variant, pl.col("split") == "train")
        if train.height == 0:
            continue
        best = train.sort(["pnl", "roi_on_capital"], descending=True).head(1)
        label = best["spread"][0]
        for split in ("val", "test"):
            row = out.filter(
                pl.col("variant") == variant, pl.col("split") == split, pl.col("spread") == label
            )
            if row.height:
                chosen.append(row.with_columns(pl.lit(label).alias("chosen_on_train")).to_dicts()[0])
    # imitate has no grid choice
    for split in ("val", "test"):
        row = out.filter(pl.col("variant") == "imitate_top_mm", pl.col("split") == split)
        if row.height:
            d = row.to_dicts()[0]
            d["chosen_on_train"] = d["spread"]
            chosen.append(d)

    chosen_df = pl.DataFrame(chosen)
    chosen_df.write_csv(REPORTS / "compete_mm_chosen.csv")

    meta = {
        "strategy": "compete_as_mm_ht_proxy",
        "not_tested": "true quote submissions / unfilled quotes / last-look",
        "proxy": "shadow_maker rule A on observed HT filled stacks",
        "top_mms": top,
        "imitate_spread": imitate,
        "caps": CAPS,
        "train": TRAIN_WEEKS, "val": VAL_WEEKS, "test": TEST_WEEKS,
        "n_ht_rfqs": req.height,
    }
    (HT_PROC / "compete_mm_meta.json").write_text(json.dumps(meta, indent=2))

    report = []
    report.append("# Halftime compete-as-market-maker proxy\n")
    report.append(
        "This is **not** the chase-after-fill copy test. Here we simulate **posting a quote** "
        "on observed HT RFQs and filling only when that quote would have beaten part of the "
        "observed maker stack (shadow-maker rule A). Unfilled RFQs remain invisible.\n"
    )
    report.append(f"- HT RFQs: {req.height}")
    report.append(f"- Imitate-top-MM additive spread (train median): {imitate:.4f}")
    report.append(f"- Caps: ${CAPS['per_request']:.0f}/RFQ, ${CAPS['per_game']:.0f}/game\n")
    report.append("## Chosen results (val / test)\n")
    if chosen_df.height:
        keep = [c for c in (
            "variant", "split", "chosen_on_train", "rfqs", "rfqs_won", "pnl",
            "capital_deployed", "roi_on_capital", "roi_ci_lo", "roi_ci_hi",
            "winners_curse_per_share", "pnl_per_won_share",
        ) if c in chosen_df.columns]
        report.append("```\n" + str(chosen_df.select(keep)) + "\n```\n")
    report.append(
        "## Interpretation\n"
        "- Positive ROI here means: *if* we had quoted into these filled HT RFQs at the "
        "tested price and displaced worse makers, settlement PnL after caps looks good.\n"
        "- It does **not** prove we would win the RFQ against unseen better quotes, nor that "
        "requesters would still request the same size.\n"
        "- Compare to chase-copy: that strategy acts *after* the fill; this one acts *as* a maker.\n"
    )
    path = REPORTS.parent.parent / "docs" / "halftime_copy" / "compete_mm_report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(report) + "\n")
    print(chosen_df)
    print("wrote", path)


if __name__ == "__main__":
    run()
