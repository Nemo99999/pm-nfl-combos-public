"""Would the edge-test strategy have made money on specific games? Same rule, fills and fees.

For each game: quotes at every decision time from the PendulumFlow books (as in the edge test),
plus, where available, from our own `/books` snapshots (branch raw-books) taken before kickoff.
Prints every trade at the primary margin and P&L by decision time and margin.
Run: python -m src.edge.game_check 2026_08_CAR_GB [more game ids]
"""
from __future__ import annotations

import gzip
import json
import sys

import polars as pl

from src.edge.compare import trades
from src.edge.market_prep import finish, markets, model_probs, quote_rows
from src.eval.market_inventory import load_config
from src.paths import RAW

PRIMARY_MARGIN = 0.02


def own_snapshot_quotes(game_ids: list[str], cfg: dict) -> pl.DataFrame:
    """Quotes from our own pregame /books snapshots (latest one before kickoff per game)."""
    mk = markets().filter(pl.col("game_id").is_in(game_ids), pl.col("resolved"))
    use = model_probs(mk).filter(pl.col("model_p").is_not_null())
    rows = []
    for gid, grp in use.group_by("game_id"):
        kickoff = grp["kickoff_utc"][0]
        files = sorted((RAW / "polymarket" / "books").rglob(f"*_{_slug_of(grp)}.json.gz"))
        best = None
        for f in files:
            rec = json.load(gzip.open(f, "rt"))
            if pl.Series([rec["fetched_to"]]).str.to_datetime(time_zone="UTC")[0] < kickoff:
                best = rec
        if best is None:
            continue
        lv = [{"asset_id": int(b["asset_id"]).to_bytes(32, "big"), "side": side, "price": float(x["price"]),
               "size": float(x["size"])} for b in best["books"] for side, key in (("bid", "bids"), ("ask", "asks"))
              for x in b[key]]
        book = pl.DataFrame(lv, schema={"asset_id": pl.Binary, "side": pl.Utf8, "price": pl.Float64, "size": pl.Float64})
        ts = pl.Series([best["fetched_from"]]).str.to_datetime(time_zone="UTC")[0]
        offset = round((kickoff - ts).total_seconds() / 60)
        rows += quote_rows(grp, book, cfg, offset, ts)
    return finish(rows).with_columns(pl.lit("own_snapshot").alias("source")) if rows else pl.DataFrame()


def _slug_of(grp: pl.DataFrame) -> str:
    g = pl.read_parquet(RAW.parent / "processed" / "nfl_games.parquet").filter(pl.col("game_id") == grp["game_id"][0]).row(0, named=True)
    return f"nfl-{g['away_team'].lower()}-{g['home_team'].lower()}-{g['kickoff_utc']:%Y-%m-%d}"


def summarize(q: pl.DataFrame, cfg: dict) -> None:
    bet = cfg["taker"]["bet_usd"]
    fam = pl.when(pl.col("family") == "props").then(pl.lit("props")).otherwise(pl.col("market_type"))
    rows = []
    for m in cfg["taker"]["margins"]:
        t = trades(q, "model_p", m, bet)
        if t.height:
            rows.append(t.with_columns(fam.alias("fam"), pl.lit(m).alias("margin")))
    if not rows:
        print("no trades")
        return
    t = pl.concat(rows, how="diagonal_relaxed")
    print(t.group_by("source", "offset_min", "margin").agg(pl.len().alias("trades"), pl.col("pnl").sum().round(2),
                                                           (pl.col("pnl").sum() / pl.col("stake").sum()).round(3).alias("roi"))
          .sort("source", "offset_min", "margin"))
    prim = t.filter(pl.col("margin") == PRIMARY_MARGIN)
    print(prim.group_by("source", "offset_min", "fam").agg(pl.len().alias("trades"), pl.col("pnl").sum().round(2),
                                                           (pl.col("pnl").sum() / pl.col("stake").sum()).round(3).alias("roi"))
          .sort("source", "offset_min", "fam"))
    show = prim.filter(pl.col("offset_min") <= 100).sort("source", "offset_min", "edge", descending=[False, False, True])
    print(show.select("source", "offset_min", "market_type", "player", "line", "outcome", pl.col("model_p").round(3),
                      pl.col("fill_price").round(3), pl.col("edge").round(3), "final_price", pl.col("pnl").round(2)))


def main() -> None:
    games = sys.argv[1:]
    cfg = load_config()
    from src.edge.market_prep import build_quotes
    q = build_quotes(games).with_columns(pl.lit("archive").alias("source"))
    own = own_snapshot_quotes(games, cfg)
    if own.height:
        q = pl.concat([q, own], how="diagonal_relaxed")
    pl.Config.set_tbl_rows(120)
    pl.Config.set_tbl_width_chars(200)
    pl.Config.set_tbl_cols(12)
    for src, part in q.group_by("source"):
        print(f"\n=== source: {src[0]} ===")
        summarize(part, cfg)


if __name__ == "__main__":
    main()
