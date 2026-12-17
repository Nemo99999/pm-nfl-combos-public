"""Evaluate the correlation-aware pricer against independence and the market price.

Universe: all-NFL combos, every leg pregame at trade time, every leg resolved, outcome 0/1.
Calibration: the copula shrinkage lambda is chosen on NFL weeks 1-5 by log loss over same-game
combos made only of game-line legs (the only ones lambda affects whose leg prices are reliable);
results are reported on weeks 6-7, split by whether a combo contains player-prop legs.

Run: python -m src.eval.pricer_eval   -> reports/pricer_*.csv, reports/pricer_calibration.png
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.paths import PROCESSED, ROOT
from src.pricing.copula import LAMBDAS

REPORTS = ROOT / "reports"
KEY = ["tx_hash", "settlement_idx"]
PLAYER_PROP_TYPES = ["passing_yards", "passing_touchdowns", "passing_completions", "passing_attempts",
                     "rushing_yards", "receiving_yards", "receptions", "anytime_touchdowns",
                     "two_plus_touchdowns", "first_touchdowns", "team_first_touchdowns",
                     "longest_reception"]
TRAIN_WEEKS = [1, 2, 3, 4, 5]
TEST_WEEKS = [6, 7]


def load() -> pl.DataFrame:
    t = pl.read_parquet(PROCESSED / "combo_trades.parquet").filter(
        pl.col("nfl_class") == "all_nfl", ~pl.col("any_leg_in_game"), pl.col("all_legs_resolved"),
        pl.col("yes_settlement").is_in([0.0, 1.0]), pl.col("indep_fv").is_not_null())
    games = pl.read_parquet(PROCESSED / "nfl_games.parquet").select("game_id", "week")
    legs = pl.read_parquet(PROCESSED / "combo_trade_legs.parquet").select(*KEY, "game_id")
    per = legs.join(games, on="game_id").group_by(KEY).agg(
        pl.col("week").max(), (pl.col("game_id").len() - pl.col("game_id").n_unique()).alias("extra_same_game_legs"))
    fv = pl.read_parquet(PROCESSED / "combo_fair_values.parquet")
    # player-prop legs: their Polymarket prices are not reliable probabilities (assumptions #20)
    tl = pl.read_parquet(PROCESSED / "combo_trade_legs.parquet").select(*KEY, "sportsMarketType")
    props = tl.group_by(KEY).agg(pl.col("sportsMarketType").is_in(PLAYER_PROP_TYPES).any().alias("has_prop_leg"))
    return t.join(per, on=KEY).join(fv, on=KEY).join(props, on=KEY).with_columns(
        (pl.col("extra_same_game_legs") > 0).alias("has_same_game_legs"))


def scores(y: np.ndarray, q: np.ndarray) -> dict:
    q = np.clip(q, 1e-4, 1 - 1e-4)
    return {"n": len(y), "log_loss": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
            "brier": float(np.mean((q - y) ** 2)), "mean_pred": float(q.mean()), "hit_rate": float(y.mean())}


def choose_lambda(train: pl.DataFrame) -> float:
    # calibrate only where leg probabilities are trustworthy: same-game, game-line legs only
    sub = train.filter(pl.col("has_same_game_legs"), ~pl.col("has_prop_leg"))
    y = sub["yes_settlement"].to_numpy()
    losses = {lam: scores(y, sub[f"corr_fv_{lam:g}"].to_numpy())["log_loss"] for lam in LAMBDAS}
    return min(losses, key=losses.get), losses


def main() -> None:
    d = load()
    train, test = d.filter(pl.col("week").is_in(TRAIN_WEEKS)), d.filter(pl.col("week").is_in(TEST_WEEKS))
    lam, train_losses = choose_lambda(train)
    col = f"corr_fv_{lam:g}"
    rows = []
    for split, part in (("train", train), ("test", test)):
        for scope, cond in (("same_game_lines_only", pl.col("has_same_game_legs") & ~pl.col("has_prop_leg")),
                            ("same_game_with_props", pl.col("has_same_game_legs") & pl.col("has_prop_leg")),
                            ("no_same_game_legs", ~pl.col("has_same_game_legs")), ("all", pl.lit(True))):
            p = part.filter(cond)
            if p.height == 0:
                continue
            y = p["yes_settlement"].to_numpy()
            for name, c in (("market_price", "yes_price"), ("independence", "indep_fv"),
                            (f"copula_lambda_{lam:g}", col)):
                rows.append({"split": split, "scope": scope, "predictor": name, **scores(y, p[c].to_numpy())})
    res = pl.DataFrame(rows)
    ratio = test.filter(pl.col("has_same_game_legs"), ~pl.col("has_prop_leg")).with_columns(
        pl.when(pl.col("n_legs") >= 4).then(pl.lit("4+")).otherwise(pl.col("n_legs").cast(pl.Utf8)).alias("legs")
    ).group_by("legs").agg(
        pl.len().alias("trades"),
        (pl.col("yes_price") / pl.col("indep_fv")).median().alias("price_over_indep"),
        (pl.col("yes_price") / pl.col(col)).median().alias("price_over_copula"),
        pl.col("yes_settlement").mean().alias("hit_rate"),
        pl.col("yes_price").mean().alias("mean_price"), pl.col(col).mean().alias("mean_copula"),
        pl.col("indep_fv").mean().alias("mean_indep")).sort("legs")
    REPORTS.mkdir(exist_ok=True)
    res.write_csv(REPORTS / "pricer_scores.csv")
    ratio.write_csv(REPORTS / "pricer_same_game_ratios.csv")
    pl.DataFrame({"lambda": list(train_losses), "train_log_loss": list(train_losses.values())}
                 ).write_csv(REPORTS / "pricer_lambda.csv")
    reliability(test.filter(pl.col("has_same_game_legs"), ~pl.col("has_prop_leg")), col)
    with pl.Config(tbl_rows=40, float_precision=4, tbl_width_chars=200):
        print(f"lambda chosen on weeks {TRAIN_WEEKS}: {lam}  (train log loss by lambda: "
              f"{ {k: round(v, 4) for k, v in train_losses.items()} })")
        print(res)
        print(ratio)


def reliability(p: pl.DataFrame, col: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bins = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 1.0])
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    y = p["yes_settlement"].to_numpy()
    for c, color, label in (("yes_price", "#2a78d6", "Market combo price"),
                            ("indep_fv", "#eb6834", "Independence"),
                            (col, "#1baf7a", "Copula (correlation-aware)")):
        q = p[c].to_numpy(); idx = np.digitize(q, bins) - 1
        pts = [(q[idx == b].mean(), y[idx == b].mean()) for b in range(len(bins) - 1) if (idx == b).sum() >= 15]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor="#fcfcfb", markeredgewidth=2, label=label)
    ax.plot([0, 1], [0, 1], color="#52514e", linewidth=1, linestyle=(0, (4, 3)))
    lim = float(max(p["yes_price"].quantile(0.99), 0.1))
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_title(f"Same-game game-line combos, test weeks {TEST_WEEKS} (n={p.height})", loc="left",
                 color="#0b0b0b")
    ax.set_xlabel("predicted probability (bins with >= 15 trades)", color="#52514e")
    ax.set_ylabel("realised YES rate", color="#52514e")
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors="#52514e", length=0)
    ax.legend(frameon=False, labelcolor="#52514e", fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(REPORTS / "pricer_calibration.png"); plt.close(fig)


if __name__ == "__main__":
    main()
