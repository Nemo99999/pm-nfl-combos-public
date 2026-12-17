"""Evidence-based secondary fills after an idle-window MM signal.

After a train-selected MM fills at YES price P, look for the first later filled
RFQ on the same combo (still in idle universe). Shadow-maker rule A: displace
makers with worse YES than P; fill those shares at P.

Run: python -m src.research.pregame_copy.secondary_fills
"""
from __future__ import annotations

import json

import polars as pl

from src.research.pregame_copy import TEST_WEEKS, TRAIN_WEEKS
from src.research.pregame_copy.assume_fill import (
    ALL_WEEKS,
    DOCS,
    KEY,
    REPORTS,
    _idle_universe,
    _successful_makers,
    _wallet_stats,
)

SIG = ["signal_tx", "signal_settlement_idx"]
DELAY_BUCKETS = [
    (0, 60, "<1 min"),
    (60, 300, "1–5 min"),
    (300, 900, "5–15 min"),
    (900, 3600, "15 min–1 h"),
    (3600, 6 * 3600, "1–6 h"),
    (6 * 3600, 24 * 3600, "6–24 h"),
    (24 * 3600, 1e12, ">24 h"),
]


def _first_later_opps(req: pl.DataFrame, fills: pl.DataFrame, makers: list[str]) -> pl.DataFrame:
    sig = (
        fills.filter(pl.col("maker").is_in(makers))
        .join(req, on=KEY)
        .select(
            pl.col("tx_hash").alias("signal_tx"),
            pl.col("settlement_idx").alias("signal_settlement_idx"),
            "combo_condition_id",
            pl.col("maker").alias("signal_maker"),
            pl.col("maker_yes").alias("signal_yes"),
            pl.col("fill_shares").alias("signal_shares"),
            pl.col("block_time").alias("signal_time"),
            "week",
            "yes_settlement",
        )
    )
    later = req.select(
        pl.col("tx_hash").alias("later_tx"),
        pl.col("settlement_idx").alias("later_settlement_idx"),
        "combo_condition_id",
        pl.col("block_time").alias("later_time"),
        pl.col("shares").alias("later_shares"),
        "yes_settlement",
    )
    pairs = (
        sig.join(later, on="combo_condition_id", suffix="_l")
        .filter(pl.col("later_time") > pl.col("signal_time"))
        .with_columns(
            (pl.col("later_time") - pl.col("signal_time")).dt.total_seconds().alias("delay_s")
        )
    )
    stacks = {
        (g["tx_hash"][0], g["settlement_idx"][0]): g
        for g in fills.partition_by(KEY, maintain_order=True)
    }
    rows = []
    for r in pairs.sort("signal_time", "later_time").iter_rows(named=True):
        stack = stacks.get((r["later_tx"], r["later_settlement_idx"]))
        if stack is None:
            continue
        quote = float(r["signal_yes"])
        worse = stack.filter(pl.col("maker_yes") > quote)
        won = min(
            float(worse["fill_shares"].sum()) if worse.height else 0.0,
            float(r["later_shares"]),
        )
        rows.append({
            "signal_tx": r["signal_tx"],
            "signal_settlement_idx": r["signal_settlement_idx"],
            "later_tx": r["later_tx"],
            "later_settlement_idx": r["later_settlement_idx"],
            "combo_condition_id": r["combo_condition_id"],
            "signal_maker": r["signal_maker"],
            "signal_yes": quote,
            "signal_shares": float(r["signal_shares"]),
            "signal_time": r["signal_time"],
            "later_time": r["later_time"],
            "delay_s": r["delay_s"],
            "week": r["week"],
            "yes_settlement": float(r["yes_settlement"]),
            "later_shares": float(r["later_shares"]),
            "won_shares": won,
            "pnl": won * (quote - float(r["yes_settlement"])),
            "capital": won * (1 - quote),
            "filled": won > 0,
        })
    if not rows:
        return pl.DataFrame(), sig
    first = (
        pl.DataFrame(rows)
        .sort("delay_s")
        .unique(SIG, keep="first")
    )
    return first, sig


def _coverage(sig: pl.DataFrame, first: pl.DataFrame) -> pl.DataFrame:
    if first.height == 0:
        return sig.with_columns(
            pl.lit(False).alias("had_later_rfq"),
            pl.lit(False).alias("filled"),
            pl.lit(0.0).alias("won_shares"),
            pl.lit(0.0).alias("pnl"),
            pl.lit(0.0).alias("capital"),
        )
    return (
        sig.join(
            first.select(*SIG, "later_tx", "delay_s", "won_shares", "pnl", "capital", "filled"),
            on=SIG,
            how="left",
        )
        .with_columns(
            pl.col("later_tx").is_not_null().alias("had_later_rfq"),
            pl.col("filled").fill_null(False),
            pl.col("won_shares").fill_null(0.0),
            pl.col("pnl").fill_null(0.0),
            pl.col("capital").fill_null(0.0),
        )
    )


def _split_rows(observed: pl.DataFrame, first: pl.DataFrame) -> list[dict]:
    rows = []
    for label, weeks in (("train", TRAIN_WEEKS), ("test", TEST_WEEKS), ("all", ALL_WEEKS)):
        o = observed.filter(pl.col("week").is_in(weeks))
        f = first.filter(pl.col("week").is_in(weeks)) if first.height else first
        filled = f.filter(pl.col("filled")) if f.height else f
        n = o.height
        n_later = int(o["had_later_rfq"].sum())
        n_fill = int(o["filled"].sum())
        pnl = float(o["pnl"].sum())
        cap = float(o["capital"].sum())
        shares = float(o["won_shares"].sum())
        rows.append({
            "label": label,
            "n_signals": n,
            "n_with_later_rfq": n_later,
            "frac_with_later_rfq": n_later / n if n else float("nan"),
            "n_would_fill": n_fill,
            "frac_fill_of_signals": n_fill / n if n else float("nan"),
            "frac_fill_of_later": n_fill / n_later if n_later else float("nan"),
            "won_shares": shares,
            "pnl": pnl,
            "capital": cap,
            "roi": pnl / cap if cap > 0 else float("nan"),
            "n_gated_first_opp": f.height if f.height else 0,
            "n_gated_filled": filled.height if filled.height else 0,
            "gated_pnl": float(filled["pnl"].sum()) if filled.height else 0.0,
            "gated_capital": float(filled["capital"].sum()) if filled.height else 0.0,
            "gated_roi": (
                float(filled["pnl"].sum()) / float(filled["capital"].sum())
                if filled.height and float(filled["capital"].sum()) > 0
                else float("nan")
            ),
            "gated_shares": float(filled["won_shares"].sum()) if filled.height else 0.0,
        })
    return rows


def _delay_rows(filled: pl.DataFrame, weeks: list[int] | None, label: str) -> list[dict]:
    d0 = filled if weeks is None else filled.filter(pl.col("week").is_in(weeks))
    total_pnl = float(d0["pnl"].sum()) if d0.height else 0.0
    out = []
    for lo, hi, name in DELAY_BUCKETS:
        d = d0.filter(pl.col("delay_s") >= lo, pl.col("delay_s") < hi)
        pnl = float(d["pnl"].sum()) if d.height else 0.0
        cap = float(d["capital"].sum()) if d.height else 0.0
        shares = float(d["won_shares"].sum()) if d.height else 0.0
        out.append({
            "split": label,
            "delay": name,
            "n": d.height,
            "won_shares": shares,
            "pnl": pnl,
            "capital": cap,
            "roi": pnl / cap if cap > 0 else float("nan"),
            "pct_of_pnl": (100 * pnl / total_pnl) if total_pnl else 0.0,
        })
    return out


def run() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "tables").mkdir(parents=True, exist_ok=True)

    req, fills = _idle_universe()
    makers = _successful_makers(_wallet_stats(fills, req, TRAIN_WEEKS))
    first, sig = _first_later_opps(req, fills, makers)
    observed = _coverage(sig, first)
    filled = first.filter(pl.col("filled")) if first.height else first

    summary = pl.DataFrame(_split_rows(observed, first))
    delay = pl.DataFrame(
        _delay_rows(filled, None, "all")
        + _delay_rows(filled, TRAIN_WEEKS, "train")
        + _delay_rows(filled, TEST_WEEKS, "test")
    )

    first.write_csv(REPORTS / "secondary_first_opp.csv")
    observed.write_csv(REPORTS / "secondary_all_signals.csv")
    summary.write_csv(REPORTS / "secondary_summary.csv")
    delay.write_csv(REPORTS / "secondary_delay_pnl.csv")
    summary.write_csv(DOCS / "tables" / "secondary_summary.csv")
    delay.write_csv(DOCS / "tables" / "secondary_delay_pnl.csv")
    if filled.height:
        filled.write_csv(DOCS / "tables" / "secondary_filled.csv")

    def _fmt_cov(r: dict) -> str:
        return (
            f"- **{r['label']}**: signals={r['n_signals']:,}, later print="
            f"{r['n_with_later_rfq']:,} ({100 * r['frac_with_later_rfq']:.1f}%), "
            f"would fill={r['n_would_fill']:,} ({100 * r['frac_fill_of_signals']:.1f}% of signals), "
            f"shares={r['won_shares']:,.0f}, PnL=${r['pnl']:+,.1f}, "
            f"capital=${r['capital']:,.1f}, ROI="
            + (f"{100 * r['roi']:+.1f}%" if r["roi"] == r["roi"] else "n/a")
        )

    lines = [
        "# Idle-window secondary copy fills (evidence-based)\n",
        "## Rule\n",
        "1. Train-selected idle-window MM fills at YES price **P** → signal.\n",
        "2. Find the **first later filled RFQ** on the same combo (still idle).\n",
        "3. Shadow-maker rule A: if any maker in that stack has worse YES than P, "
        "we take those shares at P (capped by later RFQ size).\n",
        "4. No later print → unfilled (not counted as a secondary fill).\n",
        "\n## Coverage vs assume-fill\n",
        "Assume-fill treats every signal as filled. Secondary fills only count tape evidence.\n",
    ]
    for r in summary.iter_rows(named=True):
        lines.append(_fmt_cov(r))

    lines += [
        "\n## Volume on fills that clear the shadow test\n",
        "| Split | Fills | Shares | Maker capital |\n",
        "|-------|------:|-------:|--------------:|\n",
    ]
    for r in summary.iter_rows(named=True):
        lines.append(
            f"| {r['label']} | {r['n_gated_filled']:,} | {r['gated_shares']:,.0f} | "
            f"${r['gated_capital']:,.0f} |"
        )

    lines.append("\n## PnL by delay (signal → first later print), filled only\n")
    for split in ("all", "test"):
        lines.append(f"\n### {split}\n")
        lines.append("| Delay | n | PnL | Capital | ROI | % of PnL |")
        lines.append("|-------|--:|----:|--------:|----:|---------:|")
        for r in delay.filter(pl.col("split") == split).iter_rows(named=True):
            roi = f"{100 * r['roi']:+.1f}%" if r["roi"] == r["roi"] else "n/a"
            lines.append(
                f"| {r['delay']} | {r['n']} | ${r['pnl']:+,.1f} | ${r['capital']:,.1f} | "
                f"{roi} | {r['pct_of_pnl']:.1f}% |"
            )

    lines += [
        "\n## Interpretation\n",
        "- Only ~1 in 6 assume-fill signals show a competitive later fill on tape.\n",
        "- Among signals with a later print, ~half would fill at the copied P.\n",
        "- Secondary-fill delays are often tens of minutes to hours (not seconds).\n",
        "- Still missing: resting quotes and unfilled RFQs.\n",
    ]
    path = DOCS / "secondary_fills_report.md"
    path.write_text("\n".join(lines) + "\n")

    meta = {
        "n_signals": sig.height,
        "n_first_later_opp": first.height if first.height else 0,
        "n_filled": filled.height if filled.height else 0,
        "selected_makers": makers,
    }
    (REPORTS / "secondary_meta.json").write_text(json.dumps(meta, indent=2))
    print(summary)
    print("wrote", path)


if __name__ == "__main__":
    run()
