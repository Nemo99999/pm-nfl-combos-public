"""Edge-test figures (kickoff - 1 h): reliability of model vs mid, and taker ROI vs margin.

Run: python -m src.edge.plots   (after src.edge.compare) -> reports/edge/*.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from src.edge.market_prep import REPORT

SERIES = {"model_p": ("#2a78d6", "o", "Our model"), "mid": ("#eb6834", "s", "Market mid"),
          "naive_p": ("#eb6834", "s", "Mid + noise (control)")}
INK, MUTED, GRID = "#2b2b29", "#6b6a64", "#e4e3de"
PANELS = ["moneyline", "totals", "prop:anytime_touchdowns", "prop:receptions", "prop:receiving_yards",
          "prop:rushing_yards", "prop:passing_yards", "prop:passing_touchdowns"]


def _title(f: str) -> str:
    return f.replace("prop:", "").replace("_", " ").capitalize()


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def reliability() -> None:
    cal = pl.read_csv(REPORT / "calibration.csv")
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4), sharex=True, sharey=True)
    for ax, fam in zip(axes.flat, PANELS):
        _style(ax)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (3, 3)))
        for pred in ("model_p", "mid"):
            c, m, lab = SERIES[pred]
            d = cal.filter(pl.col("family") == fam, pl.col("predictor") == pred, pl.col("n") >= 10).sort("bin")
            ax.plot(d["mean_p"], d["rate"], color=c, lw=2, marker=m, ms=5, label=lab)
        ax.set_title(_title(fam), fontsize=10, color=INK, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("Predicted probability", fontsize=9, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed frequency", fontsize=9, color=MUTED)
    axes.flat[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Calibration at kickoff - 1 h, 2026 weeks 1-7 (bins with >= 10 markets)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(REPORT / "calibration_model_vs_mid.png", dpi=150)


def roi() -> None:
    p = pl.read_csv(REPORT / "taker_pnl.csv").filter(pl.col("split") == "family", pl.col("offset_or_depth") == "60")
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4), sharex=True)
    for ax, fam in zip(axes.flat, PANELS):
        _style(ax)
        ax.axhline(0, color=MUTED, lw=1)
        for model, dx in (("model_p", -0.002), ("naive_p", 0.002)):
            c, m, lab = SERIES[model]
            d = p.filter(pl.col("family") == fam, pl.col("model") == model).sort("margin")
            x = d["margin"].to_numpy() + dx
            ax.plot(x, d["roi"] * 100, color=c, lw=2, marker=m, ms=5, label=lab)
            ok = d["roi_lo"].is_not_null().to_numpy()
            ax.vlines(x[ok], d["roi_lo"].to_numpy()[ok] * 100, d["roi_hi"].to_numpy()[ok] * 100, color=c, lw=1, alpha=0.6)
        ax.set_title(_title(fam), fontsize=10, color=INK, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("Required edge after fees (margin)", fontsize=9, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("ROI % (95% CI, games resampled)", fontsize=9, color=MUTED)
    axes.flat[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Paper taker at kickoff - 1 h: $100 bets walking the book, net of fees", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(REPORT / "taker_roi_vs_margin.png", dpi=150)


if __name__ == "__main__":
    reliability()
    roi()
