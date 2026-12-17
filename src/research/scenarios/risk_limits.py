"""Do simple risk limits help a copy book? Three limits, fixed before testing (Sunney, 2026-11-17):
  one per combo   copy each combo at most once
  per-game cap    at most 3% of week-start equity committed to any one game per week (a copy counts
                  against every game its legs are in)
  loss stop       no new copies once the week's settled losses pass 10% of week-start equity
Each is tested on its own on top of the base rule, and all three together.

Base rule (as the live paper trade): $10,000 bankroll, 0.5% of week-start equity at risk per copy
(never more than the later request had room for), at most 20% of week-start equity of new risk per
week, copies taken in the order we would be filled (the later request's time), held to settlement.
Settled = last leg's start + 4 h (SETTLE_LAG); only losses settled before a copy count for the stop.

Settings:
  backtest  NFL weeks 4-9 (weeks 1-3 are where the top 15 were picked), real fills, pregame or halftime
  paper     the week-10 live paper trade (data/live/paper_2026-11-15_NFL_week10/scored_fills.csv),
            scored after the fact: it shows how much the limits would have changed that weekend only
Books as in the paper trade: top 2, top 15, YES price < 10c, 8+ legs, maker stake >= $500 / $1,000, every maker.
Games per combo: event slugs of its legs (combo_legs.parquet; player-prop events folded into their game).
Outputs: reports/scenarios/risk_limits.csv, risk_limits_paths.csv
Run: python -m src.research.scenarios.risk_limits
"""
from __future__ import annotations

from datetime import timedelta

import polars as pl

from src.paths import PROCESSED, ROOT
from src.research.scenarios.filters import features

OUT = ROOT / "reports" / "scenarios"
START, STAKE, WEEK_CAP, GAME_CAP, LOSS_STOP = 10_000.0, 0.005, 0.20, 0.03, 0.10
SETTLE_LAG = timedelta(hours=4)
RULES = {"base": set(), "one_per_combo": {"combo"}, "per_game_cap": {"game"}, "loss_stop": {"stop"}, "all_three": {"combo", "game", "stop"}}
BOOKS = ["top2", "top15", "longshot_lt10c", "legs_8plus", "stake_500plus", "stake_1000plus", "every_maker"]


def _games() -> pl.DataFrame:
    cl = pl.read_parquet(PROCESSED / "combo_legs.parquet", columns=["combo_condition_id", "event_slug"])
    return (cl.with_columns(pl.col("event_slug").str.replace(r"-player-props$", "").alias("game"))
            .group_by("combo_condition_id").agg(pl.col("game").unique().alias("games")))


def backtest() -> pl.DataFrame:
    picked = pl.read_csv(OUT / "picked.csv").filter(pl.col("sport") == "nfl").sort("rank")["maker"].to_list()
    f = features("nfl").filter(pl.col("week").is_between(4, 9))
    f = f.join(_games(), on="combo_condition_id", how="left")
    return f.select(
        pl.col("week"), pl.col("l_time").alias("fill_t"), pl.col("combo_condition_id").alias("combo"), "games",
        pl.col("sec_risk").alias("room"), pl.col("ret_per_risk").alias("ret"), pl.col("settle_at"),
        pl.col("maker").is_in(picked[:2]).alias("top2"), pl.col("top15"), (pl.col("maker_yes") < 0.10).alias("longshot_lt10c"),
        (pl.col("n_legs") >= 8).alias("legs_8plus"), (pl.col("risk") >= 500).alias("stake_500plus"),
        (pl.col("risk") >= 1000).alias("stake_1000plus"), pl.lit(True).alias("every_maker"))


def paper() -> pl.DataFrame:
    sf = pl.read_csv(ROOT / "data" / "live" / "paper_2026-11-15_NFL_week10" / "scored_fills.csv").filter(~pl.col("capped"))
    sf = sf.with_columns(pl.col("later_time").str.to_datetime(time_zone="UTC").alias("fill_t"),
                         (pl.col("last_kickoff").str.to_datetime(time_zone="UTC") + SETTLE_LAG).alias("settle_at"),
                         ((pl.col("P") - pl.col("yes")) / (1 - pl.col("P"))).alias("ret"), pl.col("games").str.split(","))
    ev = sf.filter(pl.col("book") == "every_maker").with_row_index("i")
    flags = {b: sf.filter(pl.col("book") == b).select("time", "combo", "maker", "P").unique().with_columns(pl.lit(True).alias(b)) for b in BOOKS[:-1]}
    for b, fl in flags.items():
        ev = ev.join(fl, on=["time", "combo", "maker", "P"], how="left").with_columns(pl.col(b).fill_null(False))
    return ev.select(pl.lit(10).alias("week"), "fill_t", "combo", "games", "room", "ret", "settle_at", *BOOKS[:-1],
                     pl.lit(True).alias("every_maker"))


def simulate(c: pl.DataFrame, rules: set[str]) -> tuple[list[dict], dict]:
    eq, peak, mdd, worst, path = START, START, 0.0, 0.0, []
    n = skipped = 0
    staked = pnl_all = 0.0
    seen: set[str] = set()
    for w in sorted(c["week"].unique().to_list()):
        x = c.filter(pl.col("week") == w).sort("fill_t")
        budget, game_used, done, pnl_w = WEEK_CAP * eq, {}, [], 0.0
        for r in x.iter_rows(named=True):
            t = r["fill_t"]
            if "stop" in rules and sum(p for s, p in done if s <= t) < -LOSS_STOP * eq:
                skipped += 1; continue
            if "combo" in rules and r["combo"] in seen:
                skipped += 1; continue
            stake = min(STAKE * eq, r["room"], budget)
            games = r["games"] or []
            if "game" in rules and any(game_used.get(g, 0.0) + stake > GAME_CAP * eq + 1e-9 for g in games):
                stake = min([stake] + [GAME_CAP * eq - game_used.get(g, 0.0) for g in games])
            if stake <= 0.01:
                skipped += 1; continue
            budget -= stake
            for g in games:
                game_used[g] = game_used.get(g, 0.0) + stake
            seen.add(r["combo"])
            p = 0.0 if r["ret"] is None else stake * r["ret"]
            done.append((r["settle_at"], p))
            pnl_w += p; n += 1; staked += stake
        eq += pnl_w; pnl_all += pnl_w
        worst = min(worst, pnl_w)
        peak = max(peak, eq); mdd = max(mdd, (peak - eq) / peak)
        path.append({"week": w, "equity": round(eq, 2), "pnl": round(pnl_w, 2)})
    return path, {"copies": n, "skipped": skipped, "staked": round(staked, 2), "pnl": round(pnl_all, 2),
                  "ret_per_risk": pnl_all / staked if staked else None, "bankroll_return": eq / START - 1,
                  "max_drawdown": mdd, "worst_week": round(worst, 2)}


def run() -> None:
    rows, paths = [], []
    for setting, df in [("backtest", backtest()), ("paper", paper())]:
        for book in BOOKS:
            c = df.filter(pl.col(book))
            for rule, rs in RULES.items():
                p, s = simulate(c, rs)
                rows.append({"id": f"{setting}|{book}|{rule}", "setting": setting, "book": book, "rules": rule, **s})
                paths += [{"setting": setting, "book": book, "rules": rule, **x} for x in p]
    out = pl.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_csv(OUT / "risk_limits.csv")
    pl.DataFrame(paths).write_csv(OUT / "risk_limits_paths.csv")
    pl.Config.set_tbl_rows(80); pl.Config.set_tbl_width_chars(220)
    print(out.drop("id").with_columns(pl.col("ret_per_risk", "bankroll_return", "max_drawdown").round(4)))


if __name__ == "__main__":
    run()
