"""Step 0: inventory of NFL market data and the mode decision per market family.

Inputs: nfl_markets (Polymarket catalogue, settlement) and the PendulumFlow v3 NFL extracts
(`src/ingest/mirror_books.py`). For every game and pregame decision time t = kickoff - offset,
each token's top of book is the latest best_bid_ask / price_change event (or the best levels of
a full `book` snapshot) with venue time <= t - lag. A book is usable when both sides are quoted
and the spread is at most `usable_book.max_spread` (configs/edge_test.yaml).

Mode thresholds use the primary offset (kickoff - 1h):
- game level: games whose moneyline book is usable (totals reported alongside)
- props: player-games with at least one usable prop book that also settled
Outputs: reports/market_inventory/*.csv, printed summary with the mode decision.
Run: python -m src.eval.market_inventory
"""
from __future__ import annotations

import json
from datetime import timedelta

import polars as pl
import yaml

from src.ingest.mirror_books import OUT as MIRROR
from src.paths import CONFIGS, PROCESSED, ROOT

REPORT = ROOT / "reports" / "market_inventory"
GAME_TYPES = ("moneyline", "spreads", "totals")


def load_config() -> dict:
    return yaml.safe_load((CONFIGS / "edge_test.yaml").read_text())


def markets() -> pl.DataFrame:
    return (pl.read_parquet(PROCESSED / "nfl_markets.parquet")
            .with_columns(pl.col("token_id").map_elements(lambda t: int(t).to_bytes(32, "big"),
                                                          return_dtype=pl.Binary).alias("asset_id")))


def _hour_files(t) -> list:
    h = t.replace(minute=0, second=0, microsecond=0)
    return [p for p in (MIRROR / f"{x:%Y-%m-%dT%H}.parquet" for x in (h - timedelta(hours=1), h))
            if p.exists()]


def top_of_book(files: list, assets: pl.Series, cutoff) -> pl.DataFrame:
    """Latest top of book per asset with venue time <= cutoff, from the given hour files."""
    if not files:
        return pl.DataFrame()
    lf = (pl.scan_parquet(files)
          .filter(pl.col("asset_id").is_in(assets.implode()), pl.col("timestamp") <= cutoff)
          .with_columns(pl.col("event_type").cast(pl.Utf8)))
    quotes = (lf.filter(pl.col("event_type").is_in(["best_bid_ask", "price_change"]))
              .select("asset_id", "timestamp", "best_bid", "best_ask"))
    books = (lf.filter(pl.col("event_type") == "book")
             .select("asset_id", "timestamp",
                     pl.col("bids").list.eval(pl.element().struct.field("price")).list.max().alias("best_bid"),
                     pl.col("asks").list.eval(pl.element().struct.field("price")).list.min().alias("best_ask")))
    snaps = (lf.filter(pl.col("event_type") == "book")
             .select("asset_id", pl.col("timestamp").alias("book_ts"),
                     pl.col("bids").list.eval(pl.element().struct.field("price").cast(pl.Float64)
                                              * pl.element().struct.field("size").cast(pl.Float64)).list.sum().alias("bid_depth_usd"),
                     pl.col("asks").list.eval(pl.element().struct.field("price").cast(pl.Float64)
                                              * pl.element().struct.field("size").cast(pl.Float64)).list.sum().alias("ask_depth_usd"))
             .sort("book_ts").group_by("asset_id").last())
    top = (pl.concat([quotes, books]).sort("timestamp").group_by("asset_id").last()
           .join(snaps, on="asset_id", how="left").collect())
    return top.with_columns(pl.col("best_bid").cast(pl.Float64), pl.col("best_ask").cast(pl.Float64))


def decision_books(mk: pl.DataFrame, cfg: dict) -> pl.DataFrame:
    lag = timedelta(seconds=cfg["market_data"]["lag_seconds"])
    out = []
    for kickoff, grp in mk.group_by("kickoff_utc"):
        for off in cfg["market_data"]["decision_offsets_minutes"]:
            t = kickoff[0] - timedelta(minutes=off)
            top = top_of_book(_hour_files(t), grp["asset_id"], t - lag)
            if top.height:
                out.append(top.with_columns(pl.lit(off).alias("offset_min"), pl.lit(t).alias("decision_ts")))
    tops = pl.concat(out, how="diagonal_relaxed")
    max_spread = cfg["usable_book"]["max_spread"]
    return (mk.join(tops, on="asset_id", how="inner")
            .with_columns((pl.col("best_ask") - pl.col("best_bid")).alias("spread"),
                          ((pl.col("decision_ts") - pl.col("timestamp")).dt.total_seconds()).alias("quote_age_s"))
            .with_columns((pl.col("best_bid").is_not_null() & pl.col("best_ask").is_not_null()
                           & (pl.col("spread") <= max_spread + 1e-9)).alias("usable")))


def coverage(mk: pl.DataFrame) -> pl.DataFrame:
    """Rows and event counts per game across all downloaded hours (pregame windows)."""
    lf = (pl.scan_parquet(sorted(MIRROR.glob("*.parquet")))
          .select("asset_id", pl.col("event_type").cast(pl.Utf8), "timestamp")
          .join(mk.select("asset_id", "game_id", "kickoff_utc", "family", "market_type").lazy(), on="asset_id"))
    return (lf.with_columns((pl.col("timestamp") >= pl.col("kickoff_utc")).alias("in_play"))
            .group_by("game_id", "family", "in_play", "event_type").agg(pl.len().alias("rows"),
                                                                       pl.col("asset_id").n_unique().alias("assets"))
            .collect())


def main() -> None:
    cfg = load_config()
    REPORT.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(x) for x in (MIRROR.parent / "manifest.jsonl").read_text().splitlines()]
    mk = markets()
    played = mk.filter(pl.col("game_id").is_in(
        pl.read_parquet(PROCESSED / "nfl_games.parquet").filter(pl.col("result").is_not_null())["game_id"].implode()))
    hours = sorted(m["hour"] for m in manifest)
    print(f"Mirror hours downloaded: {len(hours)} ({hours[0]} .. {hours[-1]}), "
          f"NFL rows {sum(m['rows_nfl'] for m in manifest):,}")

    cov = coverage(played)
    cov.write_csv(REPORT / "coverage_by_game.csv")
    db = decision_books(played, cfg)
    db.drop("asset_id").write_parquet(REPORT / "decision_books.parquet")

    prim = cfg["market_data"]["primary_offset_minutes"]
    fam = pl.when(pl.col("family") == "props").then(pl.lit("props")).otherwise(pl.col("market_type"))
    summ = (db.with_columns(fam.alias("t")).group_by("t", "offset_min")
            .agg(pl.col("game_id").n_unique().alias("games"), pl.len().alias("tokens"),
                 pl.col("usable").sum().alias("usable_tokens"), pl.col("spread").median().alias("median_spread"),
                 pl.col("quote_age_s").median().alias("median_quote_age_s"),
                 pl.col("bid_depth_usd").median().alias("median_bid_depth_usd"))
            .sort("t", "offset_min"))
    summ.write_csv(REPORT / "decision_books_summary.csv")
    print(summ.filter(pl.col("t").is_in(["moneyline", "spreads", "totals", "props"])))

    ml_games = db.filter(pl.col("market_type") == "moneyline", pl.col("offset_min") == prim,
                         pl.col("usable"))["game_id"].n_unique()
    tot_games = db.filter(pl.col("market_type") == "totals", pl.col("offset_min") == prim,
                          pl.col("usable"))["game_id"].n_unique()
    props = db.filter(pl.col("family") == "props", pl.col("offset_min") == prim,
                      pl.col("usable"), pl.col("resolved"), pl.col("player").is_not_null())
    pg = props.select("game_id", "player").unique().height
    by_stat = (props.group_by("market_type").agg(pl.struct("game_id", "player").n_unique().alias("player_games"),
                                                pl.col("condition_id").n_unique().alias("markets"))
               .sort("player_games", descending=True))
    by_stat.write_csv(REPORT / "props_usable_by_stat.csv")
    print(by_stat)

    m = cfg["modes"]
    game_mode = m["game_level"] if m["game_level"] != "auto" else ("on" if ml_games >= m["min_games"] else "off")
    prop_mode = m["props"] if m["props"] != "auto" else ("A" if pg >= m["min_player_games"] else "B")
    decision = {"games_usable_moneyline": ml_games, "games_usable_totals": tot_games,
                "player_games_usable_props": pg, "game_level_comparison": game_mode, "props_mode": prop_mode}
    (REPORT / "mode_decision.json").write_text(json.dumps(decision, indent=2))
    print(f"\nGame-level market comparison: {game_mode.upper()} - {ml_games} games with a usable moneyline "
          f"book at kickoff -{prim} min ({tot_games} with a usable totals book); threshold {m['min_games']}.")
    print(f"Props: MODE {prop_mode} - {pg} player-games with a usable, settled prop book at kickoff "
          f"-{prim} min; threshold {m['min_player_games']}.")


if __name__ == "__main__":
    main()
