"""Every fill in Polymarket's single-game NFL markets, with the wallet on each side (Data API v2).

`GET data-api.polymarket.com/v2/trades?condition=<up to 20 ids>&taker_only=false` serves each fill
once per side (taker and maker rows); a second pass with taker_only=true marks which rows are the
taker's. Markets: every game-line and player-prop market of played 2026 games in `nfl_markets`
with volume >= MIN_VOLUME. Cursor pagination; raw pages are kept per game.

Raw:    data/raw/polymarket/trades/<game_id>.jsonl.gz  ({"pass": all|taker, "rows": [...]} per page)
Output: data/processed/nfl_trades.parquet  one row per fill side: wallet, side, token_id,
        condition_id, outcome_index, size, price, ts, tx_hash, is_taker, game_id, kickoff_utc
Run: python -m src.ingest.nfl_trades
"""
from __future__ import annotations

import gzip
import json
import time

import polars as pl
import requests

from src.paths import PROCESSED, RAW

API = "https://data-api.polymarket.com/v2/trades"
HEADERS = {"User-Agent": "pm-nfl-combos research (course project)"}
MIN_VOLUME = 100.0
BATCH = 20
OUT = RAW / "polymarket" / "trades"


def _get(params: dict) -> dict:
    delay = 1.0
    for attempt in range(8):
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
        except requests.ConnectionError:
            pass
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise RuntimeError(f"trades request failed: {params}")


def pages(conditions: list[str], taker_only: bool):
    base = {"condition": ",".join(conditions), "taker_only": str(taker_only).lower()}
    j = _get({**base, "limit": 1000})
    while True:
        yield j["data"] or []
        cur = (j.get("pagination") or {}).get("next_cursor")
        if not cur:
            return
        j = _get({**base, "cursor": cur})


def fetch_game(game_id: str, conditions: list[str]) -> None:
    path = OUT / f"{game_id}.jsonl.gz"
    if path.exists():
        return
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt") as f:
        for i in range(0, len(conditions), BATCH):
            for taker_only, name in ((False, "all"), (True, "taker")):
                for rows in pages(conditions[i:i + BATCH], taker_only):
                    f.write(json.dumps({"pass": name, "rows": rows}) + "\n")
    tmp.rename(path)


def build(games: pl.DataFrame) -> pl.DataFrame:
    key = ["transaction_hash", "proxy_wallet", "token_id", "side", "size", "price"]
    frames = []
    for g in games.iter_rows(named=True):
        path = OUT / f"{g['game_id']}.jsonl.gz"
        if not path.exists():
            continue
        rows = {"all": [], "taker": []}
        for line in gzip.open(path, "rt"):
            rec = json.loads(line)
            rows[rec["pass"]] += rec["rows"]
        if not rows["all"]:
            continue
        cols = key + ["condition_id", "outcome_index", "timestamp"]
        a = pl.DataFrame([{k: r[k] for k in cols} for r in rows["all"]], infer_schema_length=None)
        t = (pl.DataFrame([{k: r[k] for k in key} for r in rows["taker"]], infer_schema_length=None)
             .unique().with_columns(pl.lit(True).alias("is_taker")) if rows["taker"] else None)
        a = a.unique(cols)
        a = a.join(t, on=key, how="left") if t is not None else a.with_columns(pl.lit(None).alias("is_taker"))
        frames.append(a.with_columns(pl.col("is_taker").fill_null(False), pl.lit(g["game_id"]).alias("game_id"),
                                     pl.lit(g["kickoff_utc"]).alias("kickoff_utc")))
    df = pl.concat(frames, how="diagonal_relaxed")
    return df.select(
        pl.col("proxy_wallet").str.to_lowercase().alias("wallet"), "side", pl.col("token_id").cast(pl.Utf8),
        "condition_id", pl.col("outcome_index").cast(pl.Int32), pl.col("size").cast(pl.Float64),
        pl.col("price").cast(pl.Float64), pl.from_epoch("timestamp", time_unit="s").dt.replace_time_zone("UTC").alias("ts"),
        pl.col("transaction_hash").alias("tx_hash"), "is_taker", "game_id", "kickoff_utc")


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    played = pl.read_parquet(PROCESSED / "nfl_games.parquet").filter(pl.col("season") == 2026, pl.col("result").is_not_null())
    mk = (pl.read_parquet(PROCESSED / "nfl_markets.parquet")
          .filter(pl.col("game_id").is_in(played["game_id"].implode()), pl.col("volume") >= MIN_VOLUME)
          .select("game_id", "kickoff_utc", "condition_id").unique())
    games = mk.select("game_id", "kickoff_utc").unique().sort("kickoff_utc")
    for i, g in enumerate(games.iter_rows(named=True)):
        conds = mk.filter(pl.col("game_id") == g["game_id"])["condition_id"].to_list()
        t0 = time.time()
        fetch_game(g["game_id"], conds)
        print(f"[{i + 1}/{games.height}] {g['game_id']}: {len(conds)} markets, {time.time() - t0:.0f} s", flush=True)
    df = build(games)
    df.write_parquet(PROCESSED / "nfl_trades.parquet")
    print(f"nfl_trades: {df.height:,} fill sides, {df['wallet'].n_unique():,} wallets, {df['game_id'].n_unique()} games; "
          f"taker rows {df['is_taker'].mean():.1%}")


if __name__ == "__main__":
    run()
