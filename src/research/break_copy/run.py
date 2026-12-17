"""Copying top combo makers during stoppages: NFL quarter breaks / two-minute warnings / halftime,
NBA quarter breaks / timeouts / halftime. Combos only (single-sport, requester buys YES, settled).

Leg state at the RFQ's block time: pregame (before the game's start), one of the game's stoppage
windows (src/research/break_copy/windows.py), or live/over. A combo is "idle" when no leg is live;
its window label is the stoppage kind of its in-window legs ("pregame" if all legs are pregame,
"multi" if legs sit in different kinds). Combos with a leg whose game cannot be dated are dropped.

Method = Vijay's idle-window maker follow (src/research/pregame_copy/assume_fill.py, reused
read-only): makers ranked on the TRAIN weeks' idle fills (>= 5 fills, MM-ish activity, ROI > 0,
top 15 by P&L), frozen; then "assume fill": on every later fill by a selected maker at YES price P
we sell the same YES shares at P (maker side, no fee) and hold to settlement. An upper bound: it
assumes we are quoted and chosen at P every time. Baselines: every maker, and every non-selected
maker. Tape check: share of signals followed by another filled RFQ on the same combo inside the same
window (the only evidence that a copier could be quoted again there). CIs resample days.
NFL train = weeks 1-3 (as Vijay), test = weeks 4-9. NBA weeks start 2026-10-20 (Tue); train =
weeks 1-2, test = week 3 onward (the season is 3 weeks old).
Outputs: reports/break_copy/{inventory,results}.csv
Run: python -m src.ingest.nba_espn && python -m src.research.break_copy.run
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import polars as pl

from src.paths import PROCESSED, ROOT
from src.research.break_copy.windows import nba_games, nba_windows, nfl_windows
from src.research.pregame_copy.assume_fill import _successful_makers

KEY = ["tx_hash", "settlement_idx"]
REPORT = ROOT / "reports" / "break_copy"
NBA_WEEK1 = datetime(2026, 10, 20, tzinfo=timezone.utc)
SPLITS = {"nfl": ([1, 2, 3], list(range(4, 10))), "nba": ([1, 2], list(range(3, 10)))}
SEED = 20261112


def _legs() -> pl.DataFrame:
    tl = pl.read_parquet(PROCESSED / "combo_trade_legs.parquet",
                         columns=[*KEY, "combo_condition_id", "condition_id", "block_time", "game_id", "kickoff_utc"])
    ev = pl.read_parquet(PROCESSED / "combo_legs.parquet", columns=["combo_condition_id", "condition_id", "event_slug"])
    return tl.join(ev, on=["combo_condition_id", "condition_id"], how="left")


def _state(legs: pl.DataFrame, win: pl.DataFrame, key: str, start_col: str) -> pl.DataFrame:
    """Per leg: 'pregame', a window kind, 'live', or null (game not dated)."""
    inw = (legs.select(*KEY, "leg_row", key, "block_time").join(win, on=key)
           .filter(pl.col("block_time") >= pl.col("start"), pl.col("block_time") < pl.col("end"))
           .group_by("leg_row").agg(pl.col("kind").first()))
    return legs.join(inw, on="leg_row", how="left").with_columns(
        pl.when(pl.col(start_col).is_null()).then(None)
        .when(pl.col("block_time") < pl.col(start_col)).then(pl.lit("pregame"))
        .when(pl.col("kind").is_not_null()).then(pl.col("kind"))
        .otherwise(pl.lit("live")).alias("state"))


def settlements(sport: str, with_last_start: bool = False) -> pl.DataFrame:
    """One row per single-sport settlement: KEY, week, label (pregame / window kind / multi / live),
    and with_last_start the latest leg game start."""
    legs = _legs().with_row_index("leg_row")
    sport_of = pl.col("event_slug").str.slice(0, 4)
    per = legs.group_by(KEY).agg((sport_of == f"{sport}-").all().alias("one_sport"))
    legs = legs.join(per.filter(pl.col("one_sport")), on=KEY).drop("one_sport")
    if sport == "nfl":
        g = pl.read_parquet(PROCESSED / "nfl_games.parquet").select("game_id", "week")
        st = _state(legs, nfl_windows(), "game_id", "kickoff_utc").join(g, on="game_id", how="left").with_columns(
            pl.col("kickoff_utc").alias("leg_start"))
    else:
        games = nba_games()
        legs = legs.with_columns(pl.col("event_slug").str.extract(r"^(nba-[a-z]+-[a-z]+-\d{4}-\d{2}-\d{2})", 1).alias("slug")
                                 ).join(games.select("slug", "espn_id", "start_utc"), on="slug", how="left")
        st = _state(legs, nba_windows(), "espn_id", "start_utc").with_columns(
            (((pl.col("start_utc") - NBA_WEEK1).dt.total_days()) // 7 + 1).cast(pl.Int32).alias("week"),
            pl.col("start_utc").alias("leg_start"))
    agg = st.group_by(KEY).agg(
        pl.col("state").is_null().any().alias("undated"),
        (pl.col("state") == "live").any().alias("any_live"),
        pl.col("state").filter(~pl.col("state").is_in(["pregame", "live"])).unique().alias("kinds"),
        pl.col("week").max(), pl.col("leg_start").max().alias("last_start"))
    return (agg.filter(~pl.col("undated"))
            .with_columns(pl.when(pl.col("any_live")).then(pl.lit("live"))
                          .when(pl.col("kinds").list.len() == 0).then(pl.lit("pregame"))
                          .when(pl.col("kinds").list.len() == 1).then(pl.col("kinds").list.first())
                          .otherwise(pl.lit("multi")).alias("label"))
            .select(*KEY, "week", "label", *(["last_start"] if with_last_start else [])))


def universe(sport: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(requests, maker fills) for requester-YES, settled, single-sport combos."""
    tr = pl.read_parquet(PROCESSED / "combo_trades.parquet").filter(
        pl.col("requester_outcome") == 0, pl.col("yes_settlement").is_not_null(), pl.col("all_legs_resolved"))
    req = tr.join(settlements(sport), on=KEY).select(*KEY, "combo_condition_id", "block_time", "week", "label",
                                                      "shares", "yes_settlement", "n_legs")
    fills = (pl.read_parquet(PROCESSED / "chain" / "combo_fills.parquet").filter(~pl.col("is_taker_side"))
             .join(req.select(KEY), on=KEY)
             .select(*KEY, "maker", pl.col("shares").alias("fill_shares"), (1 - pl.col("price")).alias("maker_yes")))
    return req, fills


def _fills_pnl(fills: pl.DataFrame, req: pl.DataFrame) -> pl.DataFrame:
    return (fills.join(req, on=KEY).with_columns(
        (pl.col("fill_shares") * (pl.col("maker_yes") - pl.col("yes_settlement"))).alias("pnl"),
        (pl.col("fill_shares") * (1 - pl.col("maker_yes"))).alias("capital"),
        pl.col("block_time").dt.date().alias("day")))


def _boot(d: pl.DataFrame, reps: int = 2000) -> tuple[float, float, float]:
    g = d.group_by("day").agg(pl.col("pnl").sum(), pl.col("capital").sum())
    n, c = g["pnl"].to_numpy(), g["capital"].to_numpy()
    if len(n) < 2 or c.sum() <= 0:
        return (n.sum() / c.sum() if c.sum() > 0 else float("nan")), float("nan"), float("nan")
    idx = np.random.default_rng(SEED).integers(0, len(n), (reps, len(n)))
    r = n[idx].sum(1) / c[idx].sum(1)
    return float(n.sum() / c.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def _requoted(req: pl.DataFrame, sport: str) -> pl.DataFrame:
    """Per settlement: is there a later filled RFQ on the same combo with the same window label
    on the same day (inside the same stoppage for short windows)?"""
    r = req.select(*KEY, "combo_condition_id", "block_time", "label")
    later = r.join(r.select("combo_condition_id", "label", pl.col("block_time").alias("t2")), on=["combo_condition_id", "label"])
    later = later.filter(pl.col("t2") > pl.col("block_time"),
                         (pl.col("t2") - pl.col("block_time")).dt.total_seconds() <= 900)
    return r.join(later.select(KEY).unique().with_columns(pl.lit(True).alias("requoted")), on=KEY, how="left").with_columns(
        pl.col("requoted").fill_null(False))


def run_sport(sport: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    train, test = SPLITS[sport]
    req, fills = universe(sport)
    idle = req.filter(pl.col("label") != "live")
    f = _fills_pnl(fills, idle)
    st = (f.filter(pl.col("week").is_in(train)).group_by("maker").agg(
        pl.len().alias("n_fills"), pl.col("pnl").sum(), pl.col("capital").sum(), pl.col("week").n_unique().alias("n_weeks"))
        .with_columns((pl.col("pnl") / pl.col("capital")).alias("roi"),
                      ((pl.col("n_fills") >= 10) & (pl.col("n_weeks") >= 2)).alias("is_mm_candidate")))
    picked = _successful_makers(st)
    inv = (req.group_by("label").agg(pl.len().alias("rfqs"), pl.col("week").is_in(test).sum().alias("rfqs_test"),
                                     pl.col("combo_condition_id").n_unique().alias("combos"))
           .join(f.group_by("label").agg(pl.len().alias("maker_fills"),
                                         pl.col("maker").is_in(picked).sum().alias("picked_fills")), on="label", how="left")
           .with_columns(pl.lit(sport).alias("sport")).sort("rfqs", descending=True))
    rq = _requoted(idle, sport)
    ft = f.filter(pl.col("week").is_in(test)).join(rq.select(*KEY, "requoted"), on=KEY)
    rows = []
    for label in ["pregame", *sorted(set(ft["label"].unique().to_list()) - {"pregame"})]:
        d = ft.filter(pl.col("label") == label)
        for grp, sel in (("picked makers", pl.col("maker").is_in(picked)), ("other makers", ~pl.col("maker").is_in(picked)),
                         ("every maker", pl.lit(True))):
            x = d.filter(sel)
            if x.height == 0:
                continue
            roi, lo, hi = _boot(x)
            rows.append({"sport": sport, "window": label, "group": grp, "fills": x.height, "rfqs": x.select(KEY).unique().height,
                         "days": x["day"].n_unique(), "pnl": float(x["pnl"].sum()), "roi": roi, "roi_lo": lo, "roi_hi": hi,
                         "requoted_share": float(x["requoted"].mean())})
    print(f"{sport}: {len(picked)} makers picked on weeks {train}; {req.height:,} requests, {idle.height:,} idle")
    return inv, pl.DataFrame(rows)


def run() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    invs, res = [], []
    for sport in ("nfl", "nba"):
        i, r = run_sport(sport)
        invs.append(i); res.append(r)
    inv, out = pl.concat(invs, how="diagonal_relaxed"), pl.concat(res)
    inv.write_csv(REPORT / "inventory.csv")
    out.write_csv(REPORT / "results.csv")
    pl.Config.set_tbl_rows(80); pl.Config.set_tbl_width_chars(220); pl.Config.set_tbl_cols(14)
    print(inv)
    print(out.with_columns(pl.col("roi", "roi_lo", "roi_hi", "requoted_share").round(3), pl.col("pnl").round(0)))


if __name__ == "__main__":
    run()
