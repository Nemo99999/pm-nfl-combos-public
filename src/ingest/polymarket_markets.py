"""Resolve combo leg position ids to Polymarket markets (Data API + Gamma API).

- data-api.polymarket.com/v2/tokens: token/position id -> condition, outcome label,
  resolution, market/event slug. Accepts comma-separated batches.
- gamma-api.polymarket.com/markets?condition_ids=...: market detail (sportsMarketType,
  line, gameStartTime, question). Gamma hides closed markets unless `closed=true`, so we
  query both closed=true and closed=false.
Raw responses are written to data/raw/polymarket/ untouched.
"""
from __future__ import annotations

import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import requests

from src.paths import RAW

DATA_API = "https://data-api.polymarket.com"
GAMMA_API = "https://gamma-api.polymarket.com"
HEADERS = {"User-Agent": "pm-nfl-combos research (course project)"}
BATCH = 50
WORKERS = 8


def _get(url: str, params: dict[str, Any] | list[tuple[str, str]]) -> Any:
    delay = 1.0
    for _ in range(6):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
        except requests.RequestException:
            pass
        time.sleep(delay)
        delay *= 2
    raise RuntimeError(f"GET {url} failed after retries")


def _chunks(xs: list[str], n: int) -> Iterable[list[str]]:
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


def _fetch_token_chunk(chunk: list[str]) -> list[dict]:
    res = _get(f"{DATA_API}/v2/tokens", {"token_id": ",".join(chunk)})
    return res.get("data", [])


def fetch_tokens(position_ids: list[str], out: Path) -> list[dict]:
    """Look up token metadata for position ids; append raw rows to `out` (jsonl.gz)."""
    ids = sorted(set(position_ids))
    chunks = list(_chunks(ids, BATCH))
    rows: list[dict] = []
    out.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool, gzip.open(out, "wt") as f:
        futs = {pool.submit(_fetch_token_chunk, c): c for c in chunks}
        for fut in as_completed(futs):
            part = fut.result()
            rows.extend(part)
            for r in part:
                f.write(json.dumps(r) + "\n")
            done += 1
            if done % 20 == 0 or done == len(chunks):
                print(f"tokens {done}/{len(chunks)} batches ({len(rows)} rows)", flush=True)
    return rows


def _fetch_gamma_chunk(chunk: list[str]) -> list[dict]:
    rows: list[dict] = []
    for closed in ("true", "false"):
        params = [("condition_ids", c) for c in chunk] + [("closed", closed), ("limit", 500)]
        r = requests.get(f"{GAMMA_API}/markets", params=params, headers=HEADERS, timeout=60)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2)
            r = requests.get(f"{GAMMA_API}/markets", params=params, headers=HEADERS, timeout=60)
        r.raise_for_status()
        rows.extend(r.json())
    return rows


def fetch_gamma_markets(condition_ids: list[str], out: Path) -> list[dict]:
    ids = sorted(set(condition_ids))
    chunks = list(_chunks(ids, BATCH))
    rows: list[dict] = []
    out.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool, gzip.open(out, "wt") as f:
        futs = {pool.submit(_fetch_gamma_chunk, c): c for c in chunks}
        for fut in as_completed(futs):
            part = fut.result()
            rows.extend(part)
            for r in part:
                f.write(json.dumps(r) + "\n")
            done += 1
            if done % 10 == 0 or done == len(chunks):
                print(f"gamma {done}/{len(chunks)} batches ({len(rows)} rows)", flush=True)
    return rows


def raw_dir() -> Path:
    return RAW / "polymarket"
