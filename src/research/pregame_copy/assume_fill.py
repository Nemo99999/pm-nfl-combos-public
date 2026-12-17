"""Idle-window assume-fill (pregame or halftime on every NFL leg):

  1) On train weeks, pick makers profitable on all-NFL combo fills in the idle window.
  2) On every fill by those makers at YES price P in that window, assume we also
     fill the same size at P and settle.

Idle window = for *every* NFL leg, at trade time the game is either
  - still before kickoff, or
  - inside a confident halftime interval.
No leg may be in Q1/Q3/Q4 (in-play, not HT).

Run: python -m src.research.pregame_copy.assume_fill
"""
from __future__ import annotations

import json

import numpy as np
import polars as pl

from src.paths import PROCESSED, ROOT
from src.research.halftime_copy.halftime import load_intervals
from src.research.pregame_copy import TEST_WEEKS, TRAIN_WEEKS

KEY = ["tx_hash", "settlement_idx"]
REPORTS = ROOT / "reports" / "pregame_copy"
DOCS = ROOT / "docs" / "pregame_copy"
ALL_WEEKS = TRAIN_WEEKS + TEST_WEEKS


def _idle_settlements() -> pl.DataFrame:
    """Settlements where every NFL leg is pregame or confident HT at block_time."""
    legs = pl.read_parquet(PROCESSED / "combo_trade_legs.parquet").select(
        *KEY, "block_time", "game_id", "kickoff_utc", "is_nfl"
    )
    ht = load_intervals().filter(pl.col("ht_confident")).select(
        "game_id", "week", "ht_start", "ht_end"
    )
    games = pl.read_parquet(PROCESSED / "nfl_games.parquet").select("game_id", "week")
    nfl = (
        legs.filter(pl.col("is_nfl"), pl.col("kickoff_utc").is_not_null())
        .join(ht, on="game_id", how="left")
        .join(games, on="game_id", how="left", suffix="_g")
        .with_columns(
            (pl.col("block_time") < pl.col("kickoff_utc")).alias("is_pregame"),
            (
                pl.col("ht_start").is_not_null()
                & (pl.col("block_time") >= pl.col("ht_start"))
                & (pl.col("block_time") < pl.col("ht_end"))
            ).alias("is_ht"),
        )
        .with_columns((pl.col("is_pregame") | pl.col("is_ht")).alias("leg_ok"))
    )
    return (
        nfl.group_by(KEY)
        .agg(
            pl.col("leg_ok").all().alias("all_legs_idle"),
            pl.col("is_ht").any().alias("any_leg_ht"),
            pl.col("is_pregame").all().alias("all_legs_pregame"),
            pl.coalesce([pl.col("week").drop_nulls().max(), pl.col("week_g").drop_nulls().max()]).alias(
                "week"
            ),
        )
        .filter(pl.col("all_legs_idle"), pl.col("week").is_not_null())
    )


def _idle_universe() -> tuple[pl.DataFrame, pl.DataFrame]:
    trades = pl.read_parquet(PROCESSED / "combo_trades.parquet")
    idle = _idle_settlements()
    req = (
        trades.join(idle, on=KEY, how="inner")
        .filter(
            pl.col("nfl_class") == "all_nfl",
            pl.col("requester_outcome") == 0,
            pl.col("yes_settlement").is_not_null(),
            pl.col("all_legs_resolved"),
            pl.col("week").is_in(ALL_WEEKS),
        )
        .select(
            *KEY, "combo_condition_id", "block_time", "week", "n_legs", "same_game",
            "shares", "yes_price", "yes_settlement", "any_leg_ht", "all_legs_pregame",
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


def _wallet_stats(fills: pl.DataFrame, req: pl.DataFrame, weeks: list[int]) -> pl.DataFrame:
    d = (
        fills.join(req.select(*KEY, "week", "yes_settlement", "same_game"), on=KEY)
        .filter(pl.col("week").is_in(weeks))
        .with_columns(
            (pl.col("fill_shares") * (pl.col("maker_yes") - pl.col("yes_settlement"))).alias("pnl"),
            (pl.col("fill_shares") * (1 - pl.col("maker_yes"))).alias("capital"),
        )
    )
    return (
        d.group_by("maker")
        .agg(
            pl.len().alias("n_fills"),
            pl.col("pnl").sum().alias("pnl"),
            pl.col("capital").sum().alias("capital"),
            pl.col("week").n_unique().alias("n_weeks"),
            pl.col("same_game").sum().alias("n_same_game"),
        )
        .with_columns(
            (pl.col("pnl") / pl.col("capital")).alias("roi"),
            (
                (pl.col("n_fills") >= 10) & (pl.col("n_weeks") >= 2)
            ).alias("is_mm_candidate"),
        )
    )


def _successful_makers(stats: pl.DataFrame, head_n: int = 15) -> list[str]:
    sel = stats.filter(
        pl.col("is_mm_candidate") | (pl.col("n_fills") >= 8),
        pl.col("roi") > 0,
        pl.col("n_fills") >= 5,
    ).sort("pnl", descending=True)
    if sel.height == 0:
        sel = stats.filter(pl.col("n_fills") >= 5).sort("pnl", descending=True)
    return sel.head(head_n)["maker"].to_list()


def _assume_fill_signals(fills: pl.DataFrame, req: pl.DataFrame, makers: list[str]) -> pl.DataFrame:
    return (
        fills.filter(pl.col("maker").is_in(makers))
        .join(req, on=KEY)
        .with_columns(
            pl.col("maker_yes").alias("signal_yes"),
            pl.col("fill_shares").alias("signal_shares"),
            pl.col("maker").alias("signal_maker"),
            pl.col("block_time").alias("signal_time"),
        )
        .with_columns(
            pl.col("signal_shares").alias("won_shares"),
            (pl.col("signal_shares") * (pl.col("signal_yes") - pl.col("yes_settlement"))).alias("pnl"),
            (pl.col("signal_shares") * (1 - pl.col("signal_yes"))).alias("capital"),
            pl.lit(True).alias("filled"),
        )
    )


def _summarize(df: pl.DataFrame, label: str) -> dict:
    if df.height == 0:
        return {
            "label": label, "n_signals": 0, "n_makers": 0, "pnl": 0.0, "capital": 0.0,
            "roi": float("nan"), "avg_pnl_per_signal": float("nan"),
            "roi_lo": float("nan"), "roi_hi": float("nan"),
        }
    boot = df.with_columns(pl.col("signal_time").dt.date().alias("day"))
    g = boot.group_by("day").agg(pl.col("pnl").sum(), pl.col("capital").sum())
    if g.height >= 2 and float(g["capital"].sum()) > 0:
        n, d = g["pnl"].to_numpy(), g["capital"].to_numpy()
        idx = np.random.default_rng(0).integers(0, len(n), size=(2000, len(n)))
        ratios = n[idx].sum(1) / np.maximum(d[idx].sum(1), 1e-9)
        lo, hi = float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))
    else:
        lo = hi = float("nan")
    pnl = float(df["pnl"].sum())
    cap = float(df["capital"].sum())
    return {
        "label": label,
        "n_signals": df.height,
        "n_makers": df["signal_maker"].n_unique(),
        "pnl": pnl,
        "capital": cap,
        "roi": pnl / cap if cap > 0 else float("nan"),
        "avg_pnl_per_signal": pnl / df.height,
        "roi_lo": lo,
        "roi_hi": hi,
    }


def _fmt(r: dict) -> str:
    roi, lo, hi = r["roi"], r["roi_lo"], r["roi_hi"]
    roi_s = f"{100 * roi:+.1f}%" if roi == roi else "n/a"
    ci = f"[{100 * lo:+.1f}%, {100 * hi:+.1f}%]" if lo == lo else "[n/a]"
    return (
        f"- **{r['label']}**: n={r['n_signals']}, makers={r['n_makers']}, "
        f"PnL=${r['pnl']:+.1f}, capital=${r['capital']:.1f}, "
        f"ROI={roi_s} CI{ci}, avg/signal=${r['avg_pnl_per_signal']:+.2f}"
    )


def run() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "tables").mkdir(parents=True, exist_ok=True)

    req, fills = _idle_universe()
    train_stats = _wallet_stats(fills, req, TRAIN_WEEKS)
    screened = train_stats.height
    makers = _successful_makers(train_stats)
    chosen = train_stats.filter(pl.col("maker").is_in(makers)).sort("pnl", descending=True)

    print(
        f"idle RFQs={req.height} (all_pregame={req.filter(pl.col('all_legs_pregame')).height}, "
        f"any_ht={req.filter(pl.col('any_leg_ht')).height}) "
        f"fills={fills.height} makers_all={fills['maker'].n_unique()}"
    )
    print(f"train-screened makers (W1-3 with ≥1 fill): {screened}")
    print(f"selected successful idle-window MMs: {len(makers)}")

    sig = _assume_fill_signals(fills, req, makers)
    sig.write_csv(REPORTS / "assume_fill_signals.csv")
    sig.write_parquet(REPORTS / "assume_fill_signals.parquet")
    chosen.write_csv(REPORTS / "selected_wallets_train.csv")
    chosen.write_csv(DOCS / "tables" / "selected_wallets_train.csv")

    rows = []
    for label, weeks in (
        ("train", TRAIN_WEEKS),
        ("test", TEST_WEEKS),
        ("all", ALL_WEEKS),
    ):
        d = sig.filter(pl.col("week").is_in(weeks))
        rows.append(_summarize(d, label))
    summary = pl.DataFrame(rows)
    summary.write_csv(REPORTS / "assume_fill_summary.csv")
    summary.write_csv(DOCS / "tables" / "assume_fill_summary.csv")

    # sensitivity: select on all weeks (no holdout) — coverage only
    all_stats = _wallet_stats(fills, req, ALL_WEEKS)
    all_makers = _successful_makers(all_stats)
    meta = {
        "strategy": "idle_window_assume_fill_follow_profitable_mms",
        "idle_def": (
            "all_nfl requester-YES resolved combos where EVERY NFL leg is either "
            "before kickoff or in confident HT (no in-play non-HT legs)"
        ),
        "train_weeks": TRAIN_WEEKS,
        "test_weeks": TEST_WEEKS,
        "n_idle_rfqs": req.height,
        "n_all_pregame_rfqs": req.filter(pl.col("all_legs_pregame")).height,
        "n_any_ht_rfqs": req.filter(pl.col("any_leg_ht")).height,
        "n_idle_fills": fills.height,
        "n_makers_in_universe": fills["maker"].n_unique(),
        "n_makers_screened_train": screened,
        "n_makers_selected_train": len(makers),
        "selected_makers": makers,
        "n_makers_pass_filters_all_weeks": len(all_makers),
    }
    (REPORTS / "meta.json").write_text(json.dumps(meta, indent=2))

    lines = [
        "# Idle-window MM follow — assume-fill proxy\n",
        "## Idea\n",
        "Find market makers profitable when **every NFL combo leg is idle** "
        "(pre-kickoff **or** confident halftime), then assume we fill the same size "
        "at their exact YES price **P** and settle.\n",
        "\n## Universe\n",
        "- All-NFL combo RFQs, requester YES, resolved.\n",
        "- **Idle rule:** for every NFL leg, trade time is before that game’s kickoff "
        "**or** inside that game’s confident HT window. In-play non-HT legs disqualify "
        "the whole combo.\n",
        f"- RFQs: {req.height} "
        f"(all-pregame={req.filter(pl.col('all_legs_pregame')).height}, "
        f"any-HT={req.filter(pl.col('any_leg_ht')).height}); "
        f"maker fills: {fills.height}; unique makers: {fills['maker'].n_unique()}.\n",
        "\n## Wallet selection (train W1–3 only)\n",
        f"- Screened (any idle-window fill in train): {screened}\n",
        "- Filters: (MM-ish: ≥10 fills & ≥2 weeks, or ≥8 fills) AND ≥5 fills AND ROI > 0; "
        "rank by PnL; top 15.\n",
        f"- Selected: **{len(makers)}**\n",
        "| Wallet | Train fills | Train PnL | Train capital | Train ROI |",
        "|--------|-------------|-----------|---------------|-----------|",
    ]
    for r in chosen.iter_rows(named=True):
        lines.append(
            f"| `{r['maker'][:12]}…` | {r['n_fills']} | ${r['pnl']:+.1f} | "
            f"${r['capital']:.1f} | {100 * r['roi']:+.1f}% |"
        )
    lines.append("\n## Assume-fill results\n")
    for r in rows:
        lines.append(_fmt(r))
    lines += [
        "\n## Interpretation\n",
        "- This answers whether idle-window profitable-MM prices look good if you always "
        "got the same fill (optimistic on fill rate; honest on settlement).\n",
        "- Train selects wallets; test (W4–8) uses the frozen list with the same rule.\n",
        "- We still lack resting quotes / unfilled RFQs.\n",
    ]
    path = DOCS / "assume_fill_report.md"
    path.write_text("\n".join(lines) + "\n")
    print(summary)
    print("selected", len(makers), makers[:5], "...")
    print("wrote", path)


if __name__ == "__main__":
    run()
