"""Proxy for: successful MM fills at price P on combo C during HT
          → we offer the *exact same* maker YES quote P on C (rest / repost).

Ideal strategy needs quote submissions. Proxy uses only filled RFQs:
  1) Signal = HT maker fill by a train-qualified successful MM at YES price P on combo C.
  2) (gated) Opportunity = a later filled RFQ on the same combo_condition_id, still in HT.
  3) We quote YES sell price P into that later stack (shadow-maker rule A).
  4) PnL as maker: won_shares * (P - yes_settlement); no fee.

Variants
  - gated (original): only signals with ≥1 later same-combo HT RFQ.
  - no_second_check_observed: every signal; later RFQ → shadow fill, else unfilled (pnl=0).
  - no_second_check_assume_fill: every signal assumes fill of signal_shares at P → settlement
    (optimistic; no tape proof of a second quote).

Run: python -m src.research.halftime_copy.repost_exact_quote
"""
from __future__ import annotations

import json

import numpy as np
import polars as pl

from src.paths import PROCESSED
from src.research.halftime_copy import TEST_WEEKS, TRAIN_WEEKS, VAL_WEEKS
from src.research.halftime_copy.halftime import load_intervals
from src.research.halftime_copy.paths_util import DOCS, HT_PROC, REPORTS, ensure_dirs
from src.research.halftime_copy.wallets import load_wallet_stats

KEY = ["tx_hash", "settlement_idx"]
SIG_KEY = ["signal_tx", "signal_settlement_idx"]


def _ht_universe() -> tuple[pl.DataFrame, pl.DataFrame]:
    trades = pl.read_parquet(PROCESSED / "combo_trades.parquet")
    legs = pl.read_parquet(PROCESSED / "combo_trade_legs.parquet").select(
        *KEY, "block_time", "game_id", "kickoff_utc"
    )
    ht = load_intervals().filter(pl.col("ht_confident")).select(
        "game_id", "week", "ht_start", "ht_end"
    )
    # attach HT bounds per settlement (may have multiple games; keep earliest ht_end / latest ht_start overlap)
    hit = (
        legs.join(ht, on="game_id", how="inner")
        .filter(pl.col("block_time") >= pl.col("ht_start"), pl.col("block_time") < pl.col("ht_end"))
        .group_by(KEY)
        .agg(
            pl.col("week").max(),
            pl.col("ht_start").max().alias("ht_start"),  # conservative: must be after all starts
            pl.col("ht_end").min().alias("ht_end"),
            pl.col("kickoff_utc").max().alias("last_kickoff"),
            pl.col("game_id").drop_nulls().unique().alias("game_ids"),
        )
        .filter(pl.col("ht_start") < pl.col("ht_end"))
    )
    req = (
        trades.join(hit, on=KEY, how="inner")
        .filter(
            pl.col("nfl_class") == "all_nfl",
            pl.col("requester_outcome") == 0,
            pl.col("yes_settlement").is_not_null(),
            pl.col("all_legs_resolved"),
        )
        .select(
            *KEY, "combo_condition_id", "block_time", "week", "ht_start", "ht_end",
            "last_kickoff", "game_ids", "n_legs", "same_game", "shares",
            "yes_price", "yes_settlement", "indep_fv",
        )
    )
    fills = (
        pl.read_parquet(PROCESSED / "chain" / "combo_fills.parquet")
        .filter(~pl.col("is_taker_side"))
        .join(req.select(KEY), on=KEY)
        .select(
            *KEY, "maker", "block_number", "log_index",
            pl.col("shares").alias("fill_shares"),
            pl.col("price").alias("maker_no_price"),
            (1 - pl.col("price")).alias("maker_yes"),  # YES sell price implied by maker NO buy
            pl.col("side"),
        )
    )
    return req, fills


def _successful_makers(fills: pl.DataFrame, req: pl.DataFrame) -> list[str]:
    """Train-only: MM candidates with positive HT ROI and enough fills."""
    w = load_wallet_stats()
    # Restrict to makers that appear in train HT fills
    train_makers = (
        fills.join(req.select(*KEY, "week"), on=KEY)
        .filter(pl.col("week").is_in(TRAIN_WEEKS))["maker"]
        .unique()
        .to_list()
    )
    sel = w.filter(
        pl.col("maker").is_in(train_makers),
        pl.col("is_mm_candidate") | (pl.col("n_fills") >= 8),
        pl.col("roi_ht") > 0,
        pl.col("n_fills") >= 5,
    ).sort("pnl_ht", descending=True)
    if sel.height == 0:
        # fallback: top train HT pnl among frequent makers
        sel = w.filter(pl.col("maker").is_in(train_makers), pl.col("n_fills") >= 5).sort(
            "pnl_ht", descending=True
        )
    return sel.head(15)["maker"].to_list()


def _simulate_quote_on_stack(
    later_fills: pl.DataFrame, quote_yes: float, req_shares: float, yes_settlement: float
) -> dict:
    """Rule A: displace maker fills with maker_yes > quote_yes; fill at quote_yes."""
    worse = later_fills.filter(pl.col("maker_yes") > quote_yes)
    won = float(worse["fill_shares"].sum()) if worse.height else 0.0
    won = min(won, float(req_shares))
    pnl = won * (quote_yes - float(yes_settlement))
    capital = won * (1 - quote_yes)
    return {
        "won_shares": won,
        "pnl": pnl,
        "capital": capital,
        "n_makers_displaced": worse.height,
        "stack_best_yes": float(later_fills["maker_yes"].min()) if later_fills.height else None,
        "stack_worst_yes": float(later_fills["maker_yes"].max()) if later_fills.height else None,
    }


def build_signals(
    req: pl.DataFrame, fills: pl.DataFrame, successful: list[str]
) -> pl.DataFrame:
    """One row per successful-MM HT maker fill (the signal)."""
    return (
        fills.filter(pl.col("maker").is_in(successful))
        .join(req, on=KEY, suffix="_req")
        .rename({"maker_yes": "signal_yes", "fill_shares": "signal_shares", "maker": "signal_maker"})
        .select(
            pl.col("tx_hash").alias("signal_tx"),
            pl.col("settlement_idx").alias("signal_settlement_idx"),
            "combo_condition_id", "signal_maker", "signal_yes", "signal_shares",
            pl.col("block_time").alias("signal_time"),
            "week", "ht_end", "yes_settlement", "same_game", "n_legs",
        )
    )


def build_signals_and_opportunities(
    req: pl.DataFrame, fills: pl.DataFrame, successful: list[str]
) -> pl.DataFrame:
    """Each row: one (signal fill → later same-combo HT RFQ) pair with sim result."""
    sig = build_signals(req, fills, successful)
    later_req = req.select(
        pl.col("tx_hash").alias("later_tx"),
        pl.col("settlement_idx").alias("later_settlement_idx"),
        "combo_condition_id",
        pl.col("block_time").alias("later_time"),
        pl.col("shares").alias("later_shares"),
        "yes_settlement",
        "ht_end",
        "week",
    )
    pairs = (
        sig.join(later_req, on="combo_condition_id", suffix="_l")
        .filter(
            pl.col("later_time") > pl.col("signal_time"),
            pl.col("later_time") < pl.col("ht_end"),
        )
        .with_columns(
            (pl.col("later_time") - pl.col("signal_time")).dt.total_seconds().alias("delay_s")
        )
    )
    stacks: dict[tuple, pl.DataFrame] = {}
    for g in fills.partition_by(KEY, maintain_order=True):
        stacks[(g["tx_hash"][0], g["settlement_idx"][0])] = g
    rows = []
    for r in pairs.sort("signal_time", "later_time").iter_rows(named=True):
        stack = stacks.get((r["later_tx"], r["later_settlement_idx"]))
        if stack is None:
            continue
        sim = _simulate_quote_on_stack(
            stack, float(r["signal_yes"]), float(r["later_shares"]), float(r["yes_settlement"])
        )
        rows.append({
            "signal_tx": r["signal_tx"],
            "signal_settlement_idx": r["signal_settlement_idx"],
            "later_tx": r["later_tx"],
            "later_settlement_idx": r["later_settlement_idx"],
            "combo_condition_id": r["combo_condition_id"],
            "signal_maker": r["signal_maker"],
            "signal_yes": r["signal_yes"],
            "signal_shares": r["signal_shares"],
            "signal_time": r["signal_time"],
            "later_time": r["later_time"],
            "delay_s": r["delay_s"],
            "week": r["week"],
            "same_game": r["same_game"],
            "n_legs": r["n_legs"],
            "yes_settlement": r["yes_settlement"],
            "later_shares": r["later_shares"],
            **sim,
            "filled": sim["won_shares"] > 0,
            "had_later_rfq": True,
        })
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def build_all_signals_observed(sig: pl.DataFrame, first_opp: pl.DataFrame) -> pl.DataFrame:
    """Every signal; attach first later-opp shadow fill when present, else unfilled zeros."""
    if first_opp.height == 0:
        return sig.with_columns(
            pl.lit(None).cast(pl.Utf8).alias("later_tx"),
            pl.lit(None).cast(pl.Int64).alias("later_settlement_idx"),
            pl.lit(None).cast(pl.Datetime(time_unit="us", time_zone="UTC")).alias("later_time"),
            pl.lit(None).cast(pl.Float64).alias("delay_s"),
            pl.lit(None).cast(pl.Float64).alias("later_shares"),
            pl.lit(0.0).alias("won_shares"),
            pl.lit(0.0).alias("pnl"),
            pl.lit(0.0).alias("capital"),
            pl.lit(0).alias("n_makers_displaced"),
            pl.lit(None).cast(pl.Float64).alias("stack_best_yes"),
            pl.lit(None).cast(pl.Float64).alias("stack_worst_yes"),
            pl.lit(False).alias("filled"),
            pl.lit(False).alias("had_later_rfq"),
        )
    opp = first_opp.select(
        *SIG_KEY, "later_tx", "later_settlement_idx", "later_time", "delay_s",
        "later_shares", "won_shares", "pnl", "capital", "n_makers_displaced",
        "stack_best_yes", "stack_worst_yes", "filled",
    )
    return (
        sig.join(opp, on=SIG_KEY, how="left")
        .with_columns(
            pl.col("later_tx").is_not_null().alias("had_later_rfq"),
            pl.col("won_shares").fill_null(0.0),
            pl.col("pnl").fill_null(0.0),
            pl.col("capital").fill_null(0.0),
            pl.col("n_makers_displaced").fill_null(0),
            pl.col("filled").fill_null(False),
        )
    )


def build_all_signals_assume_fill(sig: pl.DataFrame) -> pl.DataFrame:
    """Optimistic: after every signal, assume we fill signal_shares at exact P (no later RFQ needed)."""
    return sig.with_columns(
        pl.col("signal_shares").alias("won_shares"),
        (pl.col("signal_shares") * (pl.col("signal_yes") - pl.col("yes_settlement"))).alias("pnl"),
        (pl.col("signal_shares") * (1 - pl.col("signal_yes"))).alias("capital"),
        pl.lit(True).alias("filled"),
        pl.lit(False).alias("had_later_rfq"),
        pl.lit(None).cast(pl.Float64).alias("delay_s"),
        pl.col("signal_time").alias("later_time"),
    )


def _summarize(df: pl.DataFrame, label: str) -> dict:
    empty = {
        "label": label, "n_pairs": 0, "n_signals_with_opp": 0, "n_filled": 0,
        "n_had_later_rfq": 0, "pnl": 0.0, "capital": 0.0, "roi": float("nan"),
        "win_rate": float("nan"), "roi_lo": float("nan"), "roi_hi": float("nan"),
        "median_delay_s": float("nan"), "avg_pnl_per_signal": float("nan"),
    }
    if df.height == 0:
        return empty
    won = df.filter(pl.col("filled"))
    time_col = "later_time" if "later_time" in df.columns and df["later_time"].null_count() < df.height else "signal_time"
    boot = df.with_columns(pl.col(time_col).dt.date().alias("day"))
    g = boot.group_by("day").agg(pl.col("pnl").sum(), pl.col("capital").sum())
    if g.height >= 2 and float(g["capital"].sum()) > 0:
        n, d = g["pnl"].to_numpy(), g["capital"].to_numpy()
        idx = np.random.default_rng(0).integers(0, len(n), size=(2000, len(n)))
        ratios = n[idx].sum(1) / np.maximum(d[idx].sum(1), 1e-9)
        lo, hi = float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))
    else:
        lo = hi = float("nan")
    cap = float(df["capital"].sum())
    pnl = float(df["pnl"].sum())
    n_later = (
        int(df["had_later_rfq"].sum())
        if "had_later_rfq" in df.columns
        else (
            df.select("later_tx", "later_settlement_idx").drop_nulls().unique().height
            if "later_tx" in df.columns
            else 0
        )
    )
    delay = df["delay_s"].drop_nulls() if "delay_s" in df.columns else pl.Series([], dtype=pl.Float64)
    return {
        "label": label,
        "n_pairs": df.height,
        "n_signals_with_opp": df.select(*SIG_KEY).unique().height,
        "n_later_rfqs": (
            df.select("later_tx", "later_settlement_idx").drop_nulls().unique().height
            if "later_tx" in df.columns
            else 0
        ),
        "n_had_later_rfq": n_later,
        "n_filled": won.height,
        "fill_rate": won.height / df.height,
        "won_shares": float(df["won_shares"].sum()),
        "pnl": pnl,
        "capital": cap,
        "roi": pnl / cap if cap > 0 else float("nan"),
        "avg_pnl_per_signal": pnl / df.height,
        "win_rate": float((won["pnl"] > 0).mean()) if won.height else float("nan"),
        "avg_delay_s": float(delay.mean()) if delay.len() else float("nan"),
        "median_delay_s": float(delay.median()) if delay.len() else float("nan"),
        "roi_lo": lo,
        "roi_hi": hi,
    }


def _fmt_row(r: dict) -> str:
    roi = r["roi"]
    roi_s = f"{100 * roi:+.1f}%" if roi == roi else "n/a"
    lo, hi = r["roi_lo"], r["roi_hi"]
    ci = (
        f"CI[{100 * lo:+.1f}, {100 * hi:+.1f}]"
        if lo == lo and hi == hi
        else "CI[n/a]"
    )
    fr = r.get("fill_rate")
    fr_s = f"{100 * fr:.0f}%" if fr is not None and fr == fr else "n/a"
    med = r.get("median_delay_s")
    med_s = f"{med:.0f}s" if med is not None and med == med else "n/a"
    avg = r.get("avg_pnl_per_signal")
    avg_s = f"${avg:+.2f}" if avg is not None and avg == avg else "n/a"
    return (
        f"- **{r['label']}**: n={r['n_pairs']}, filled={r['n_filled']} ({fr_s}), "
        f"later_rfq={r.get('n_had_later_rfq', 0)}, PnL=${r['pnl']:+.1f}, "
        f"avg/signal={avg_s}, ROI={roi_s} {ci}, median delay={med_s}"
    )


def run() -> None:
    ensure_dirs()
    req, fills = _ht_universe()
    successful = _successful_makers(fills, req)
    print(f"HT RFQs={req.height} fills={fills.height} successful_makers={len(successful)}")

    sig = build_signals(req, fills, successful)
    print(f"signal fills by successful MMs: {sig.height}")

    pairs = build_signals_and_opportunities(req, fills, successful)
    if pairs.height:
        pairs.write_parquet(HT_PROC / "repost_exact_quote_pairs.parquet")
        pairs.write_csv(REPORTS / "repost_exact_quote_pairs.csv")
        first = (
            pairs.sort("signal_time", "delay_s")
            .unique(SIG_KEY, keep="first")
        )
    else:
        first = pl.DataFrame()
        print("No later same-combo HT opportunities for gated proxy.")

    if first.height:
        first.write_csv(REPORTS / "repost_exact_quote_first_opp.csv")

    # --- no second check: every signal ---
    observed = build_all_signals_observed(sig, first)
    assume = build_all_signals_assume_fill(sig)
    observed.write_csv(REPORTS / "repost_exact_quote_all_signals_observed.csv")
    assume.write_csv(REPORTS / "repost_exact_quote_all_signals_assume_fill.csv")
    observed.write_parquet(HT_PROC / "repost_exact_quote_all_signals_observed.parquet")
    assume.write_parquet(HT_PROC / "repost_exact_quote_all_signals_assume_fill.parquet")

    rows = []
    for split, weeks in (("train", TRAIN_WEEKS), ("val", VAL_WEEKS), ("test", TEST_WEEKS), ("all", None)):
        if pairs.height:
            d = pairs if weeks is None else pairs.filter(pl.col("week").is_in(weeks))
            f = first if weeks is None else first.filter(pl.col("week").is_in(weeks))
            rows.append(_summarize(d, f"all_later_opps_{split}"))
            rows.append(_summarize(f, f"first_later_opp_{split}"))
        o = observed if weeks is None else observed.filter(pl.col("week").is_in(weeks))
        a = assume if weeks is None else assume.filter(pl.col("week").is_in(weeks))
        rows.append(_summarize(o, f"no_second_check_observed_{split}"))
        rows.append(_summarize(a, f"no_second_check_assume_fill_{split}"))

    if first.height:
        for lo, hi, name in ((0, 30, "0_30s"), (30, 120, "30_120s"), (120, 300, "2_5m"), (300, 10_000, "5m_plus")):
            rows.append(_summarize(
                first.filter(pl.col("delay_s") >= lo, pl.col("delay_s") < hi),
                f"first_opp_delay_{name}",
            ))

    summary = pl.DataFrame(rows)
    summary.write_csv(REPORTS / "repost_exact_quote_summary.csv")

    if first.height:
        first = first.with_columns(
            (pl.col("signal_yes") < pl.col("stack_best_yes")).alias("would_be_best"),
            (pl.col("signal_yes") < pl.col("stack_worst_yes")).alias("would_beat_someone"),
        )

    meta = {
        "strategy": "repost_exact_quote_after_successful_mm_ht_fill",
        "variants": [
            "first_later_opp (gated on later same-combo HT RFQ)",
            "no_second_check_observed (all signals; unfilled if no later RFQ)",
            "no_second_check_assume_fill (all signals; assume fill signal_shares at P)",
        ],
        "successful_makers": successful,
        "n_ht_rfqs": req.height,
        "n_signal_fills": sig.height,
        "n_pairs": pairs.height if pairs.height else 0,
        "n_signals_with_first_opp": first.height if first.height else 0,
        "n_signals_with_later_rfq": int(observed["had_later_rfq"].sum()),
        "frac_signals_with_later_rfq": float(observed["had_later_rfq"].mean()),
        "frac_first_opp_filled": float(first["filled"].mean()) if first.height else None,
        "frac_would_beat_someone": (
            float(first["would_beat_someone"].mean()) if first.height and "would_beat_someone" in first.columns else None
        ),
        "frac_would_be_best": (
            float(first["would_be_best"].mean()) if first.height and "would_be_best" in first.columns else None
        ),
    }
    (HT_PROC / "repost_exact_quote_meta.json").write_text(json.dumps(meta, indent=2))

    lines = [
        "# Repost exact quote proxy (halftime)\n",
        "## Strategy under test\n",
        "1. Identify successful HT market makers (train).\n",
        "2. When one fills at YES price **P** on combo **C** during HT → signal.\n",
        "3. Rest / offer the **exact same** maker YES quote **P** on C.\n",
        "4. Fill via shadow-maker rule A when a later stack is observed; maker fee = 0.\n",
        "\n## Variants\n",
        "- **Gated (original)**: only keep signals where the **same combo** has another "
        "filled RFQ later in that HT (second check that we get quoted again).\n",
        "- **No second check — observed**: every signal; if a later same-combo RFQ exists, "
        "shadow-fill into that stack; otherwise count as **unfilled (PnL $0)**.\n",
        "- **No second check — assume fill**: every signal assumes we fill `signal_shares` "
        "at exact P and settle (optimistic; no tape proof of a second quote).\n",
        "\n## Coverage\n",
        f"- HT all-NFL YES RFQs: {req.height}\n",
        f"- Signal fills (successful MMs): {sig.height}\n",
        f"- Signals with ≥1 later same-combo HT RFQ: {int(observed['had_later_rfq'].sum())} "
        f"({100 * float(observed['had_later_rfq'].mean()):.1f}%)\n",
        f"- Total signal→later pairs: {pairs.height if pairs.height else 0}\n",
        "\n## Results — gated (first later opportunity per signal)\n",
    ]
    for r in summary.filter(pl.col("label").str.starts_with("first_later_opp_")).iter_rows(named=True):
        lines.append(_fmt_row(r))
    lines.append("\n## Results — no second check (observed fills only)\n")
    for r in summary.filter(pl.col("label").str.starts_with("no_second_check_observed_")).iter_rows(named=True):
        lines.append(_fmt_row(r))
    lines.append("\n## Results — no second check (assume fill at P)\n")
    for r in summary.filter(pl.col("label").str.starts_with("no_second_check_assume_fill_")).iter_rows(named=True):
        lines.append(_fmt_row(r))
    if first.height:
        lines.append("\n## Delay buckets (gated first opp, all weeks)\n")
        for r in summary.filter(pl.col("label").str.starts_with("first_opp_delay_")).iter_rows(named=True):
            lines.append(
                f"- {r['label']}: n={r['n_pairs']}, fill_rate={100 * (r['fill_rate'] or 0):.0f}%, "
                f"ROI={100 * r['roi']:+.1f}% , pnl=${r['pnl']:+.1f}"
                if r["roi"] == r["roi"]
                else f"- {r['label']}: n={r['n_pairs']}, fill_rate={100 * (r['fill_rate'] or 0):.0f}%, "
                f"ROI=n/a, pnl=${r['pnl']:+.1f}"
            )
    lines += [
        "\n## Interpretation\n",
        "- **Gated** overstates how often resting P gets a chance (only the rare re-quote cases).\n",
        "- **No second check / observed** is the honest fill-tape view: most signals never show "
        "another HT RFQ on C, so observed fill rate collapses.\n",
        "- **Assume fill** asks whether P itself was a good maker price if you somehow always "
        "got hit for the signal size; it is not evidence of fill probability.\n",
        "- Do not deploy unless val and test are both clearly positive with usable sample size.\n",
    ]
    path = DOCS / "repost_exact_quote_report.md"
    path.write_text("\n".join(lines) + "\n")
    # also mirror key CSVs into docs for GitHub
    docs_tables = DOCS / "tables"
    docs_tables.mkdir(parents=True, exist_ok=True)
    summary.write_csv(docs_tables / "repost_exact_quote_summary.csv")
    observed.write_csv(docs_tables / "repost_exact_quote_all_signals_observed.csv")
    assume.write_csv(docs_tables / "repost_exact_quote_all_signals_assume_fill.csv")
    if first.height:
        first.write_csv(docs_tables / "repost_exact_quote_first_opp.csv")

    print(summary.filter(pl.col("label").str.contains("no_second_check|first_later_opp")))
    print("meta", json.dumps(meta, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    run()
