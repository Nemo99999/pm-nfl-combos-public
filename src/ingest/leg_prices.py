"""Fetch 1-minute CLOB price history for every NFL leg token used in a combo.

Window per game: [kickoff - 7 days, kickoff + 5 hours] (99.9% of NFL leg trades on the
2026-10-25 test day fell inside it; trades outside get a stale or missing price, which
is flagged downstream rather than silently filled).

The selected outcome's CLOB token is looked up by the leg's position in Gamma's
`positionIds` list (same index in `clobTokenIds`).

Raw:    data/raw/polymarket/prices_history/<game_key>.json.gz   (batch API responses)
Output: data/processed/leg_tokens.parquet  leg position id -> clob token, game window
        data/processed/leg_prices.parquet  token_idx (UInt64), ts (UTC), price (float32)
        data/processed/leg_price_tokens.parquet  clob_token_id <-> token_idx
        data/processed/leg_prices_parts/   one parquet per raw game file (rebuilt when stale)

Run: python -m src.ingest.leg_prices
"""
from __future__ import annotations

import gzip
import json
import time
from datetime import timedelta

import polars as pl
import requests

from src.paths import PROCESSED, RAW

URL = "https://clob.polymarket.com/batch-prices-history"
HEADERS = {"User-Agent": "pm-nfl-combos research (course project)"}
BATCH = 20  # API maximum
BEFORE, AFTER = timedelta(days=7), timedelta(hours=5)


def leg_tokens() -> pl.DataFrame:
    legs = pl.read_parquet(PROCESSED / "combo_legs.parquet").filter(pl.col("is_nfl"))
    lm = pl.read_parquet(PROCESSED / "leg_markets.parquet")
    rows = []
    for m in lm.iter_rows(named=True):
        pos, clob = json.loads(m["positionIds"]), json.loads(m["clobTokenIds"])
        for i, (p, t) in enumerate(zip(pos, clob, strict=True)):
            rows.append({"leg_position_id": str(p), "clob_token_id": str(t), "token_outcome_index": i,
                         "condition_id": m["condition_id"], "gameStartTime": m["gameStartTime"]})
    tok = pl.DataFrame(rows).with_columns(
        pl.col("gameStartTime").str.slice(0, 19)
        .str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC").alias("game_start_utc")
    ).drop("gameStartTime")
    out = (
        legs.select("leg_position_id", "event_slug", "outcome_index").unique()
        .join(tok, on="leg_position_id", how="left")
        .with_columns(pl.col("event_slug").str.extract(r"^(nfl-[a-z]+-[a-z]+-\d{4}-\d{2}-\d{2})")
                      .alias("game_key"))
    )
    bad = out.filter(pl.col("clob_token_id").is_null()
                     | (pl.col("token_outcome_index") != pl.col("outcome_index")))
    if bad.height:
        raise SystemExit(f"{bad.height} legs without a matching CLOB token:\n{bad.head()}")
    out.write_parquet(PROCESSED / "leg_tokens.parquet")
    return out


def _fetch(tokens: list[str], start: int, end: int) -> dict[str, list]:
    body = {"markets": tokens, "start_ts": start, "end_ts": end, "fidelity": 1}
    delay = 1.0
    for _ in range(6):
        r = requests.post(URL, json=body, headers=HEADERS, timeout=120)
        if r.status_code == 200:
            return r.json()["history"]
        if r.status_code not in (429, 500, 502, 503, 504):
            raise RuntimeError(f"{r.status_code}: {r.text[:200]}")
        time.sleep(delay)
        delay *= 2
    raise RuntimeError("batch-prices-history failed after retries")


def _fetch_game(game_key: str, tokens: list[str], kickoff, raw_dir) -> str:
    path = raw_dir / f"{game_key}.json.gz"
    start, end = int((kickoff - BEFORE).timestamp()), int((kickoff + AFTER).timestamp())
    cached = json.load(gzip.open(path, "rt")) if path.exists() else {"history": {}}
    if cached.get("fetched_at", 0) < cached.get("end_ts", 0):
        cached["history"] = {}  # fetched before the window closed: incomplete, refetch
    todo = [t for t in tokens if t not in cached["history"]]
    if not todo:
        return f"{game_key}: cached"
    for i in range(0, len(todo), BATCH):
        hist = _fetch(todo[i : i + BATCH], start, end)
        for t in todo[i : i + BATCH]:
            cached["history"][t] = hist.get(t, [])
    cached.update(game_key=game_key, start_ts=start, end_ts=end, fetched_at=int(time.time()))
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(cached, f)
    tmp.rename(path)
    return f"{game_key}: {len(todo)} tokens fetched"


def run() -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    tok = leg_tokens()
    raw_dir = RAW / "polymarket" / "prices_history"
    raw_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for (game_key,), g in tok.group_by(["game_key"]):
        if game_key is None:
            continue
        jobs.append((game_key, sorted(set(g["clob_token_id"])), g["game_start_utc"].min()))
    print(f"leg_prices: {len(jobs)} games", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_fetch_game, gk, toks, ko, raw_dir) for gk, toks, ko in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(jobs)}] {fut.result()}", flush=True)

    build_prices(raw_dir)


def token_idx(clob_token_id: str) -> int:
    """Stable 64-bit key for a CLOB token id (its low 64 bits; token ids are hash-derived)."""
    return int(clob_token_id) & 0xFFFF_FFFF_FFFF_FFFF


def build_prices(raw_dir) -> None:
    """Convert each raw game file to a parquet part, then merge the parts out of core.

    Parsing every 1-minute point into Python objects for all games at once needed ~13 GB;
    one game at a time keeps memory to a single file. Parts are rebuilt only when their raw
    file is newer. Prices are keyed by `token_idx` (UInt64) instead of the 77-digit id string.
    """
    parts = PROCESSED / "leg_prices_parts"
    parts.mkdir(parents=True, exist_ok=True)
    tokens: set[str] = set()
    for path in sorted(raw_dir.glob("*.json.gz")):
        part = parts / path.name.replace(".json.gz", ".parquet")
        with gzip.open(path, "rt") as f:
            history = json.load(f)["history"]
        tokens.update(t for t, pts in history.items() if pts)
        if part.exists() and part.stat().st_mtime >= path.stat().st_mtime:
            continue
        idx, ts, px = [], [], []
        for t, pts in history.items():
            k = token_idx(t)
            for pt in pts:
                idx.append(k)
                ts.append(pt["t"])
                px.append(float(pt["p"]))
        del history
        pl.DataFrame({"token_idx": pl.Series(idx, dtype=pl.UInt64),
                      "t": pl.Series(ts, dtype=pl.Int64),
                      "price": pl.Series(px, dtype=pl.Float32)}).write_parquet(part)
    token_tbl = pl.DataFrame({"clob_token_id": sorted(tokens)}).with_columns(
        pl.col("clob_token_id").map_elements(token_idx, return_dtype=pl.UInt64).alias("token_idx"))
    if token_tbl["token_idx"].n_unique() != token_tbl.height:
        raise SystemExit("token_idx collision: switch to a wider key")
    token_tbl.write_parquet(PROCESSED / "leg_price_tokens.parquet")
    (
        pl.scan_parquet(parts / "*.parquet")
        .with_columns(pl.from_epoch("t", time_unit="s").dt.replace_time_zone("UTC").alias("ts"))
        .drop("t").unique(["token_idx", "ts"]).sort("token_idx", "ts")
        .sink_parquet(PROCESSED / "leg_prices.parquet")
    )
    n = pl.scan_parquet(PROCESSED / "leg_prices.parquet").select(pl.len()).collect().item()
    print(f"leg_prices: {n} points, {token_tbl.height} tokens")


if __name__ == "__main__":
    run()
