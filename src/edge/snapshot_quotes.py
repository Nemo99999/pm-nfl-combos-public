"""Edge-test quotes from our own pregame order-book snapshots instead of the archive.

Our collector (`src/ingest/book_snapshots.py`, branch raw-books) POSTs Polymarket `/books` for
every game kicking off within 26 h, at kickoff - {24 h, 6 h, 1 h, 15 min} of each kickoff slot,
from 2026-10-29. One run therefore holds every listed game and prop market of each game at one
instant. Each (game, snapshot) is assigned to the configured decision offset it is closest to,
if the actual time to kickoff is within TOLERANCE of it (runs start a few minutes late; a run for
one slot can also land near another slot's offset); per game and offset the closest snapshot is
kept. Quotes use the same rows as the archive version (`market_prep.quote_rows`: best bid/ask,
ask depth, $bet fill walking the asks, listed fee), so `src.edge.compare` applies unchanged.

Difference from the archive version: the book is the one we observed at `fetched_from`, and the
order is assumed to execute against it (no 30 s lag: nothing between the snapshot and the
order is observed). Snapshots exist only from 2026-10-29 (weeks 8 onward).
Outputs: data/processed/edge_quotes_own.parquet
Run: python -m src.edge.snapshot_quotes && python -m src.edge.compare --source own
"""
from __future__ import annotations

import gzip
import json

import polars as pl

from src.edge.market_prep import finish, markets, model_probs, quote_rows
from src.eval.market_inventory import load_config
from src.paths import PROCESSED, RAW

BOOKS = RAW / "polymarket" / "books"
TOLERANCE = {1440: 120, 360: 60, 60: 20, 15: 10}   # minutes either side of each offset


def snapshot_index() -> pl.DataFrame:
    """One row per (snapshot file): game_id, slug, fetched_from, minutes to kickoff."""
    rows = []
    for f in sorted(BOOKS.rglob("*.json.gz")):
        rec = json.load(gzip.open(f, "rt"))
        rows.append({"file": str(f), "game_id": rec["game_id"], "kickoff_utc": rec["kickoff_utc"],
                     "fetched_from": rec["fetched_from"], "fetched_to": rec["fetched_to"]})
    d = pl.DataFrame(rows).with_columns(pl.col("kickoff_utc", "fetched_from", "fetched_to").str.to_datetime(time_zone="UTC"))
    return d.with_columns(((pl.col("kickoff_utc") - pl.col("fetched_to")).dt.total_seconds() / 60).alias("min_to_kickoff"))


def assign(idx: pl.DataFrame, offsets: list[int]) -> pl.DataFrame:
    """Closest snapshot to each configured offset, within TOLERANCE, taken before kickoff."""
    parts = []
    for off in offsets:
        parts.append(idx.filter(pl.col("min_to_kickoff") > 0,
                                (pl.col("min_to_kickoff") - off).abs() <= TOLERANCE[off])
                     .with_columns(pl.lit(off).alias("offset_min"), (pl.col("min_to_kickoff") - off).abs().alias("gap"))
                     .sort("gap").group_by("game_id", "offset_min").first())
    return pl.concat(parts)


def build() -> pl.DataFrame:
    cfg = load_config()
    played = pl.read_parquet(PROCESSED / "nfl_games.parquet").filter(pl.col("result").is_not_null())["game_id"]
    pick = assign(snapshot_index(), cfg["market_data"]["decision_offsets_minutes"]).filter(
        pl.col("game_id").is_in(played.implode()))
    mk = markets().filter(pl.col("game_id").is_in(pick["game_id"].unique().implode()), pl.col("resolved"))
    use = model_probs(mk).filter(pl.col("model_p").is_not_null())
    rows = []
    for r in pick.sort("game_id", "offset_min").iter_rows(named=True):
        grp = use.filter(pl.col("game_id") == r["game_id"])
        if grp.height == 0:
            continue
        rec = json.load(gzip.open(r["file"], "rt"))
        lv = [{"asset_id": int(b["asset_id"]).to_bytes(32, "big"), "side": side, "price": float(x["price"]),
               "size": float(x["size"])} for b in rec["books"] for side, key in (("bid", "bids"), ("ask", "asks"))
              for x in b[key]]
        book = pl.DataFrame(lv, schema={"asset_id": pl.Binary, "side": pl.Utf8, "price": pl.Float64, "size": pl.Float64})
        rows += [x | {"actual_min_to_kickoff": round(r["min_to_kickoff"], 1)}
                 for x in quote_rows(grp, book, cfg, r["offset_min"], r["fetched_from"])]
    return finish(rows).with_columns(pl.lit("own_snapshot").alias("source"))


def run() -> None:
    q = build()
    q.write_parquet(PROCESSED / "edge_quotes_own.parquet")
    print(f"edge_quotes_own: {q.height:,} token x decision rows, {q['game_id'].n_unique()} games, weeks "
          f"{sorted(q['week'].unique().to_list())}; fillable at ${load_config()['taker']['bet_usd']}: "
          f"{q['fill_price'].is_not_null().mean():.1%}")
    print(q.group_by("offset_min").agg(pl.col("game_id").n_unique().alias("games"),
                                       pl.col("actual_min_to_kickoff").min().alias("min_actual"),
                                       pl.col("actual_min_to_kickoff").max().alias("max_actual")).sort("offset_min"))


if __name__ == "__main__":
    run()
