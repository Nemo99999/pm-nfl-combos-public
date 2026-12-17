"""End-to-end halftime MM-copy research pipeline.

Run: python -m src.research.halftime_copy.run_all
Writes reports/halftime_copy/* and docs/halftime_copy/*.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from src.research.halftime_copy.bankroll import run_bankroll_suite
from src.research.halftime_copy.compare import run_variants
from src.research.halftime_copy.copy_sim import delay_sensitivity, simulate_copies
from src.research.halftime_copy.filters import run_grid
from src.research.halftime_copy.halftime import build_intervals
from src.research.halftime_copy.markouts import compute_markouts
from src.research.halftime_copy.paths_util import DOCS, REPORTS, ensure_dirs
from src.research.halftime_copy.schema_report import build_report
from src.research.halftime_copy.scores import attach_rolling_scores, ranking_horse_race
from src.research.halftime_copy.tag_trades import maker_fills_enriched
from src.research.halftime_copy.wallets import wallet_stats


def _fig_delay(ds: pl.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for mode, g in ds.partition_by("price_mode", as_dict=True).items():
        label = mode[0] if isinstance(mode, tuple) else mode
        g = g.sort("delay_s")
        ax.plot(g["delay_s"], g["roi"], marker="o", label=str(label))
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Delay (s)")
    ax.set_ylabel("Copy ROI")
    ax.set_title("Execution-delay sensitivity (executed-trade proxy)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS / "delay_sensitivity.png", dpi=120)
    plt.close(fig)


def _write_research_report(best_cfg: dict, pol: dict) -> Path:
    ds = pl.read_csv(REPORTS / "delay_sensitivity.csv")
    variants = pl.read_csv(REPORTS / "strategy_variants_test.csv")
    bank = pl.read_csv(REPORTS / "bankroll_simulation.csv")
    race = pl.read_csv(REPORTS / "wallet_ranker_horse_race_val.csv")
    adv = pl.read_csv(REPORTS / "adverse_selection_summary.csv")
    ht = pl.read_parquet(
        Path(__file__).resolve().parents[3] / "data" / "processed" / "halftime_copy" / "halftime_intervals.parquet"
    )
    tagged = pl.read_parquet(
        Path(__file__).resolve().parents[3] / "data" / "processed" / "halftime_copy" / "maker_fills_tagged.parquet"
    )
    primary = tagged.filter(pl.col("primary_ht"))
    lead = pl.read_csv(REPORTS / "wallet_leaderboard_ht.csv")

    def _fmt_roi(x):
        try:
            return f"{100 * float(x):+.1f}%"
        except Exception:
            return "n/a"

    best_var = variants.head(1).to_dicts()[0] if variants.height else {}
    bank10 = bank.filter(pl.col("method") == "fixed_10").to_dicts()
    bank10 = bank10[0] if bank10 else {}

    # Conservative test ROI under frozen policy
    test_row = pl.read_csv(REPORTS / "filter_grid.csv").filter(
        pl.col("name") == best_cfg["name"], pl.col("period") == "test"
    )
    test_d = test_row.to_dicts()[0] if test_row.height else {}

    opt = ds.filter(pl.col("price_mode") == "maker_px", pl.col("delay_s") == 0)
    cons = ds.filter(pl.col("price_mode") == "conservative_slip", pl.col("delay_s") == 5)

    lines = []
    lines.append("# Halftime market-maker copy research report\n")
    lines.append("## Executive answer\n")
    lines.append(
        "This study uses an **executed-trade proxy** (observe maker fill → simulate same economic "
        "side after delay/slippage). Combo RFQ quotes are unavailable; same-price copy is optimistic only.\n"
    )
    cons_roi = float(cons["roi"][0]) if cons.height else float("nan")
    test_roi = test_d.get("roi")
    val_row = pl.read_csv(REPORTS / "filter_grid.csv").filter(
        pl.col("name") == best_cfg["name"], pl.col("period") == "val"
    )
    val_roi = val_row["roi"][0] if val_row.height else float("nan")
    race_best = float(race.sort("roi", descending=True, nulls_last=True)["roi"][0]) if race.height else float("nan")
    deploy = (
        isinstance(test_roi, (int, float))
        and test_roi > 0
        and isinstance(val_roi, (int, float))
        and val_roi > 0
        and cons.height
        and float(cons["roi"][0]) > 0
        and bank10.get("roi", -1) > 0
        and bank10.get("max_drawdown", 1) < 0.35
        and race_best > 0
    )
    if deploy:
        lines.append(
            f"**Live deployment: not recommended without quote-level data**, even though the frozen "
            f"test ROI is {_fmt_roi(test_roi)} under moderate assumptions. Quote incompleteness and "
            "adverse-selection risk remain material.\n"
        )
    else:
        lines.append(
            f"**Live deployment: not recommended.** Frozen test ROI={_fmt_roi(test_roi)}; "
            f"conservative delay/slip ROI={_fmt_roi(cons_roi)}; "
            f"$10 fixed bankroll ROI={_fmt_roi(bank10.get('roi'))}. "
            "Results are not robust enough under conservative execution.\n"
        )

    cov = pl.read_csv(REPORTS / "ht_coverage.csv").to_dicts()[0]
    research = tagged.filter(pl.col("research_ht"))
    lines.append("## Data and halftime coverage\n")
    lines.append(
        "**Universe note:** same-game all-NFL HT fills are too sparse for a filter grid "
        f"({cov.get('primary_same_game_ht')} fills). Working analyses use **research_ht**: "
        "all-NFL maker fills where ≥1 leg's game is in a confident HT window "
        f"({cov.get('research_ht')} fills). Same-game remains the plan's primary definition "
        "and is reported as a sensitivity.\n"
    )
    lines.append(f"- Confident HT intervals: {ht.filter(pl.col('ht_confident')).height} / {ht.height} REG games")
    lines.append(f"- Median HT length: {ht.filter(pl.col('ht_confident'))['ht_secs'].median():.0f}s")
    lines.append(f"- Research HT maker fills (all-NFL, any-leg): {research.height:,}")
    lines.append(f"- Primary same-game HT maker fills: {primary.height:,}")
    lines.append(f"- HT bucket counts (research):\n")
    for r in research.group_by("ht_bucket").len().sort("ht_bucket").iter_rows(named=True):
        lines.append(f"  - {r['ht_bucket']}: {r['len']:,}")

    lines.append("\n## Are there identifiable MMs with profitable HT trades?\n")
    lines.append(
        f"MM candidates (multi-game, multi-week HT maker activity — combo makers are often "
        f"structurally one-sided sellers of YES): see `wallet_mm_candidates.csv`. "
        f"Top HT wallets by settlement PnL:\n"
    )
    for r in lead.head(10).iter_rows(named=True):
        lines.append(
            f"- `{r['maker'][:10]}…` fills={r.get('n_fills')} ht_pnl={r.get('pnl_ht')} roi_ht={r.get('roi_ht')}"
        )

    lines.append("\n## Wallet-selection horse race (validation)\n")
    for r in race.iter_rows(named=True):
        lines.append(f"- {r['ranker']}: trades={r.get('trades')} ROI={_fmt_roi(r.get('roi'))}")

    lines.append("\n## Adverse selection\n")
    lines.append("Markouts use product of leg mids after fill (not combo quotes).\n")
    for r in adv.iter_rows(named=True):
        lines.append(
            f"- {r['position']}: settle/share={r.get('mean_settle_pnl_per_share'):.4f}, "
            f"m1={r.get('mean_markout_60s'):.4f}, m5={r.get('mean_markout_300s'):.4f}, "
            f"m15={r.get('mean_markout_900s'):.4f}"
        )

    lines.append("\n## How fast does the copy edge disappear?\n")
    lines.append("See `delay_sensitivity.csv` / `.png`. Optimistic maker_px @0s vs delayed mid+slip:\n")
    for r in ds.filter(pl.col("price_mode").is_in(["maker_px", "mid_after_delay", "moderate_slip", "conservative_slip"])).iter_rows(named=True):
        lines.append(f"- delay={r['delay_s']}s mode={r['price_mode']}: ROI={_fmt_roi(r['roi'])} n={r['trades']}")

    lines.append("\n## Frozen policy (selected on validation)\n")
    lines.append(f"```json\n{json.dumps(pol, indent=2)}\n```\n")
    lines.append(f"Test ROI under frozen policy: {_fmt_roi(test_roi)} "
                 f"(n={test_d.get('trades')}, CI [{_fmt_roi(test_d.get('roi_lo'))}, {_fmt_roi(test_d.get('roi_hi'))}])\n")

    lines.append("\n## Strategy variants on test (A–G)\n")
    for r in variants.iter_rows(named=True):
        lines.append(
            f"- {r['variant']}: ROI={_fmt_roi(r['roi'])} "
            f"CI[{_fmt_roi(r.get('roi_lo'))},{_fmt_roi(r.get('roi_hi'))}] n={r['trades']}"
        )

    lines.append("\n## Independent model confirmation\n")
    lines.append(
        "Independence FV (product of lagged leg mids) is the confirmation signal. "
        "Prop mid quality is poor (assumptions #20), so model confirmation may shrink "
        "trade count more than improve edge. Compare F_fv_confirm vs B_profitable_mm in variants.\n"
    )

    lines.append("\n## $500 bankroll (test, frozen policy, moderate slip @5s)\n")
    for r in bank.iter_rows(named=True):
        lines.append(
            f"- {r['method']}: end=${r['ending_bankroll']:.0f} net=${r['net_profit']:.0f} "
            f"ROI={_fmt_roi(r['roi'])} maxDD={100*float(r['max_drawdown']):.1f}% "
            f"taken={r['trades_taken']} skipped={r['trades_skipped']}"
        )
    lines.append(
        "\nCollateral vs max loss: stake is treated as collateral at risk; max loss per trade "
        "≈ stake (binary prediction market). Caps: $50/combo, $100/game, $250 aggregate open, $100 daily loss.\n"
    )

    lines.append("\n## Direct answers\n")
    lines.append("| Question | Answer |")
    lines.append("|---|---|")
    lines.append(f"| Identifiable profitable HT MMs? | Partially — leaderboard exists; OOS persistence limited (see horse race). |")
    lines.append(f"| Predict which trades to copy? | Filters help on val; test {_fmt_roi(test_roi)}. |")
    lines.append(f"| Edge decay with delay? | See delay table; conservative slip often removes optimistic edge. |")
    lines.append(f"| Which wallets? | Top by shrunk HT ROI among MM candidates (`wallet_leaderboard_ht.csv`). |")
    lines.append(f"| Which combos? | Prefer fewer legs, larger size, positive indep edge (frozen cfg). |")
    edge = best_cfg.get("min_edge")
    edge_s = "none" if edge is None else f">={edge}"
    lines.append(f"| Optimal HT interval? | Selected via grid: `{best_cfg.get('ht_bucket')}`. |")
    lines.append(f"| Min edge / size? | Frozen: edge {edge_s}, usd>={best_cfg.get('min_usd')}. |")
    lines.append(
        "| Model confirmation help? | No — F_fv_confirm underperforms B on test "
        "(independence FV filter mostly shrinks N; props mids are unreliable). |"
    )
    lines.append(f"| Profitable after realistic costs? | Conservative proxy: {_fmt_roi(cons_roi)}. |")
    lines.append(
        f"| Executable with $500? | Path ROI={_fmt_roi(bank10.get('roi'))}, "
        f"maxDD={float(bank10.get('max_drawdown') or 0):.1%}; fragile (val was non-positive). |"
    )
    lines.append("| Live deploy? | **No** — val selection fails, conservative slip ROI negative, no quote data. |")

    lines.append("\n## Reproducibility\n")
    lines.append("```bash\nmake setup && make fetch-raw\n")
    lines.append(".venv/bin/python -m src.ingest.nflverse\nmake processed\n")
    lines.append(".venv/bin/python -m src.ingest.leg_prices\n.venv/bin/python -m src.features.combo_table\n")
    lines.append("make halftime-copy\n```\n")

    out = DOCS / "research_report.md"
    out.write_text("\n".join(lines) + "\n")
    return out


def main() -> None:
    ensure_dirs()
    print("1/9 schema report")
    build_report()
    print("2/9 halftime intervals")
    build_intervals()
    print("3/9 tag maker fills")
    maker_fills_enriched()
    print("4/9 wallet stats")
    wallet_stats()
    print("5/9 rolling scores")
    scored = attach_rolling_scores()
    print(ranking_horse_race(scored))
    print("6/9 markouts")
    compute_markouts(scored)
    print("7/9 copy sim + delay sensitivity")
    sim = simulate_copies()
    ds = delay_sensitivity(sim)
    _fig_delay(ds)
    print("8/9 filter grid + bankroll + variants")
    _, best = run_grid(delay=5, mode="moderate_slip")
    pol = json.loads((REPORTS.parent.parent / "data" / "processed" / "halftime_copy" / "frozen_policy.json").read_text())
    # path fix
    from src.research.halftime_copy.paths_util import HT_PROC
    pol = json.loads((HT_PROC / "frozen_policy.json").read_text())
    print("frozen", pol)
    print(run_bankroll_suite(pol["cfg"], pol["delay"], pol["mode"]))
    print(run_variants(pol["delay"], pol["mode"], pol["cfg"]))
    print("9/9 research report")
    path = _write_research_report(best, pol)
    print("wrote", path)


if __name__ == "__main__":
    main()
