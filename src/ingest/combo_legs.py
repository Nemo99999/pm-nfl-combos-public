"""Resolve every combo leg to its Polymarket market and flag NFL legs.

Input:  data/processed/chain/combo_registry.parquet
Raw:    data/raw/polymarket/tokens/<run>.jsonl.gz, data/raw/polymarket/gamma_markets/<run>.jsonl.gz
Output: data/processed/combo_legs.parquet   one row per (combo, leg)
        data/processed/leg_markets.parquet  one row per leg market (NFL legs: Gamma detail)

Run: python -m src.ingest.combo_legs
"""
from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone

import polars as pl

from src.ingest.polymarket_markets import fetch_gamma_markets, fetch_tokens, raw_dir
from src.paths import PROCESSED


def _read(path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(x) for x in f]


def run(refresh: bool = False) -> None:
    reg = pl.read_parquet(PROCESSED / "chain" / "combo_registry.parquet")
    legs = (
        reg.select("combo_condition_id", "legs")
        .with_columns(pl.col("legs").list.eval(pl.int_range(pl.len())).alias("leg_idx"))
        .explode("legs", "leg_idx")
        .rename({"legs": "leg_position_id"})
    )
    wanted = set(legs["leg_position_id"].to_list())

    # tokens already looked up in earlier raw files are not refetched
    tok_dir = raw_dir() / "tokens"
    known: dict[str, dict] = {}
    if not refresh:
        for p in sorted(tok_dir.glob("*.jsonl.gz")):
            for r in _read(p):
                known[r["token_id"]] = r
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # re-query legs that were unresolved when last looked up
    missing = sorted(t for t in wanted if t not in known or not known[t].get("resolved"))
    print(f"token lookup: known={len(known)} missing={len(missing)}", flush=True)
    if missing:
        for r in fetch_tokens(missing, tok_dir / f"{stamp}.jsonl.gz"):
            known[r["token_id"]] = r
    tokens = pl.DataFrame([known[t] for t in wanted if t in known], infer_schema_length=None)

    combo_legs = legs.join(
        tokens.select(
            pl.col("token_id").alias("leg_position_id"),
            "condition_id",
            "outcome_index",
            "outcome",
            "market_slug",
            "event_slug",
            "title",
            "resolved",
            "final_price",
        ),
        on="leg_position_id",
        how="left",
    ).with_columns(pl.col("event_slug").str.starts_with("nfl-").alias("is_nfl"))

    # Gamma detail for NFL leg markets only
    gm_dir = raw_dir() / "gamma_markets"
    nfl_conds = set(combo_legs.filter(pl.col("is_nfl"))["condition_id"].drop_nulls().to_list())
    gamma: dict[str, dict] = {}
    if not refresh:
        for p in sorted(gm_dir.glob("*.jsonl.gz")):
            for r in _read(p):
                gamma[r["conditionId"]] = r
    todo = sorted(nfl_conds - set(gamma))
    if todo:
        for r in fetch_gamma_markets(todo, gm_dir / f"{stamp}.jsonl.gz"):
            gamma[r["conditionId"]] = r
    cols = ["conditionId", "id", "question", "slug", "sportsMarketType", "line",
            "gameStartTime", "outcomes", "outcomePrices", "closed", "umaResolutionStatus",
            "closedTime", "comboStatus", "clobTokenIds", "positionIds", "orderPriceMinTickSize"]
    leg_markets = pl.DataFrame(
        [{k: (json.dumps(g[k]) if isinstance(g.get(k), (list, dict)) else g.get(k)) for k in cols}
         for c, g in gamma.items() if c in nfl_conds],
        schema={k: (pl.Float64 if k in ("line", "orderPriceMinTickSize")
                    else pl.Boolean if k == "closed" else pl.Utf8) for k in cols},
    ).rename({"conditionId": "condition_id", "id": "gamma_market_id"})

    combo_legs.write_parquet(PROCESSED / "combo_legs.parquet")
    leg_markets.write_parquet(PROCESSED / "leg_markets.parquet")
    unresolved = combo_legs.filter(pl.col("condition_id").is_null()).height
    print(f"legs={combo_legs.height} unresolved_legs={unresolved} "
          f"nfl_legs={combo_legs['is_nfl'].sum()} nfl_markets={leg_markets.height}")


if __name__ == "__main__":
    run()
