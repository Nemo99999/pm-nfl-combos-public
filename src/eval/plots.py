"""Milestone I figures (static PNGs for the course report).

1. baseline_price_ratio.png   combo price / independence FV by leg count, cross- vs same-game
2. baseline_requester_roi.png requester ROI after fees by bucket, 95% game-day bootstrap CI
3. baseline_calibration.png   reliability of market price vs independence FV

Colors: categorical slots 1-2 of the dataviz reference palette (blue, orange); text in ink
tokens, recessive grid, thin marks. Run after src.eval.baseline:
    python -m src.eval.plots
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.eval.baseline import REPORTS, _boot_ci, load_universe, pnl  # noqa: E402

SERIES = {"cross_game": "#2a78d6", "same_game": "#eb6834"}  # slots 1, 2
MARKET, INDEP = "#2a78d6", "#eb6834"
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
LABELS = {"cross_game": "Cross-game", "same_game": "Same-game"}
BUCKETS = ["2", "3", "4", "5+"]


def _style(ax, title: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for s in ax.spines.values():
        s.set_visible(False)


def _fig():
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    return fig, ax


def price_ratio(u: pl.DataFrame) -> None:
    fig, ax = _fig()
    x = np.arange(len(BUCKETS))
    for k, (scope, color) in enumerate(SERIES.items()):
        meds, lo, hi, ns = [], [], [], []
        for b in BUCKETS:
            r = u.filter(pl.col("game_scope") == scope, pl.col("legs_bucket") == b)
            r = (r["yes_price"] / r["indep_fv"]).to_numpy()
            ns.append(len(r))
            meds.append(np.median(r) if len(r) else np.nan)
            lo.append(np.quantile(r, 0.25) if len(r) else np.nan)
            hi.append(np.quantile(r, 0.75) if len(r) else np.nan)
        xs = x + (k - 0.5) * 0.22
        ax.vlines(xs, lo, hi, color=color, linewidth=2)
        ax.scatter(xs, meds, color=color, s=40, zorder=3, edgecolor=SURFACE, linewidth=2,
                   label=f"{LABELS[scope]} (median, IQR)")
        for xi, m, n in zip(xs, meds, ns):
            if n:
                ax.annotate(f"n={n}", (xi, m), xytext=(6, 0), textcoords="offset points",
                            color=INK_2, fontsize=7, va="center")
    ax.axhline(1, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_yscale("log")
    ax.set_xticks(x, [f"{b} legs" for b in BUCKETS])
    _style(ax, "Combo price relative to independence fair value", "price / product of leg prices (log)")
    ax.legend(frameon=False, labelcolor=INK_2, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(REPORTS / "baseline_price_ratio.png")
    plt.close(fig)


def requester_roi(p: pl.DataFrame) -> None:
    fig, ax = _fig()
    x = np.arange(len(BUCKETS))
    for k, (scope, color) in enumerate(SERIES.items()):
        pts = []
        for b in BUCKETS:
            g = p.filter(pl.col("game_scope") == scope, pl.col("legs_bucket") == b)
            if g.height == 0:
                pts.append((np.nan, np.nan, np.nan))
                continue
            lo, hi = _boot_ci(g, "requester_pnl", "usd")
            pts.append((g["requester_pnl"].sum() / g["usd"].sum(), lo, hi))
        roi, lo, hi = map(np.array, zip(*pts))
        xs = x + (k - 0.5) * 0.22
        ax.vlines(xs, lo, hi, color=color, linewidth=2)
        ax.scatter(xs, roi, color=color, s=40, zorder=3, edgecolor=SURFACE, linewidth=2,
                   label=f"{LABELS[scope]} (95% CI, game-day bootstrap)")
    ax.axhline(0, color=INK_2, linewidth=1)
    ax.set_xticks(x, [f"{b} legs" for b in BUCKETS])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    days = p["day"].n_unique()
    _style(ax, f"Requester (taker) ROI after fees, {p.height:,} settled trades, {days} day(s)",
           "P&L / stake")
    ax.legend(frameon=False, labelcolor=INK_2, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(REPORTS / "baseline_requester_roi.png")
    plt.close(fig)


def calibration(p: pl.DataFrame) -> None:
    y = p.filter(pl.col("yes_settlement").is_in([0.0, 1.0]))
    bins = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 1.0])
    fig, ax = _fig()
    for name, color, label in (("yes_price", MARKET, "Market combo price"),
                               ("indep_fv", INDEP, "Independence fair value")):
        q, o = y[name].to_numpy(), y["yes_settlement"].to_numpy()
        idx = np.digitize(q, bins) - 1
        px, py, n = [], [], []
        for b in range(len(bins) - 1):
            m = idx == b
            if m.sum() >= 10:
                px.append(q[m].mean()); py.append(o[m].mean()); n.append(m.sum())
        ax.plot(px, py, color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=2, label=label)
    ax.plot([0, 1], [0, 1], color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    lim = float(max(y["yes_price"].quantile(0.99), 0.1))
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("predicted probability (bin mean, bins with >= 10 trades)", color=INK_2)
    _style(ax, "Calibration of all-NFL combos", "realized YES rate")
    ax.legend(frameon=False, labelcolor=INK_2, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(REPORTS / "baseline_calibration.png")
    plt.close(fig)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    u = load_universe()
    p = pnl(u)
    price_ratio(u)
    requester_roi(p)
    calibration(p)
    print(f"figures written to {REPORTS}")


if __name__ == "__main__":
    main()
