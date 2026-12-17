"""Snapshot live Polymarket order books for upcoming NFL games (our own order-book capture).

pmxt's archive ends 2026-08-10, so from week 8 on we record books ourselves, both as a
second source and to cross-check the third-party archive. Each run takes every NFL game
kicking off within `--horizon` hours, reads its Gamma events (game lines `nfl-<a>-<h>-<date>`
and `...-player-props`), and fetches the full book of every outcome token still accepting
orders via CLOB `POST /books` (100 tokens per call).

Snapshots are timed relative to kickoff (24 h, 6 h, 1 h, 15 min; `OFFSETS`); `plan` lists the
due times. A book's own `timestamp` (venue time, ms) is kept, so analysis uses when the book
was observed, not when the run was scheduled.

Raw (untouched API responses, one file per game per run):
  data/raw/polymarket/books/<UTC date>/<run time>_<slug>.json.gz
  {"run_ts", "fetched_from", "fetched_to", "game_id", "kickoff_utc", "slug",
   "events": [gamma event, ...], "books": [CLOB book, ...]}
Archive: orphan branch `raw-books` (`--archive`), committed by the GitHub Actions workflow
`.github/workflows/book_snapshots.yml`, started at each `plan` time by a Claude scheduled task
(GitHub's own schedule trigger ran 2.5-4.5 h late).
Run: python -m src.ingest.book_snapshots snap [--horizon 26] [--archive]
     python -m src.ingest.book_snapshots plan [--days 8]
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from datetime import datetime, timedelta, timezone

import polars as pl
import requests

from src.paths import PROCESSED, RAW

GAMMA = "https://gamma-api.polymarket.com/events"
BOOKS = "https://clob.polymarket.com/books"
HEADERS = {"User-Agent": "pm-nfl-combos research (course project)"}
EVENT_SUFFIXES = ("", "-player-props")
BATCH = 100
OFFSETS = (timedelta(hours=24), timedelta(hours=6), timedelta(hours=1), timedelta(minutes=15))
OUT = RAW / "polymarket" / "books"
ARCHIVE_BRANCH = "raw-books"  # kept apart from raw-data so CI can clone it cheaply


def _req(method: str, url: str, **kw):
    delay = 1.0
    for attempt in range(6):
        try:
            r = requests.request(method, url, headers=HEADERS, timeout=60, **kw)
            if r.status_code == 200:
                return r.json()
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
        except requests.ConnectionError:
            pass
        if attempt < 5:
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"{method} {url} failed after retries")


def slug(away: str, home: str, kickoff: datetime) -> str:
    return f"nfl-{away.lower()}-{home.lower()}-{kickoff:%Y-%m-%d}"


def upcoming(now: datetime, horizon: timedelta) -> pl.DataFrame:
    return (pl.read_parquet(PROCESSED / "nfl_games.parquet")
            .filter(pl.col("kickoff_utc") > now, pl.col("kickoff_utc") <= now + horizon)
            .sort("kickoff_utc"))


def _tokens(event: dict) -> list[str]:
    out = []
    for m in event.get("markets", []):
        if m.get("closed") or not m.get("acceptingOrders", True):
            continue
        toks = m.get("clobTokenIds")
        out += json.loads(toks) if isinstance(toks, str) else (toks or [])
    return out


def snap_game(game: dict, run_ts: datetime) -> tuple[str, int]:
    s = slug(game["away_team"], game["home_team"], game["kickoff_utc"])
    fetched_from = datetime.now(timezone.utc)
    events = []
    for suf in EVENT_SUFFIXES:
        res = _req("GET", GAMMA, params={"slug": s + suf})
        if res:
            events.append(res[0])
    tokens = [t for ev in events for t in _tokens(ev)]
    books = []
    for i in range(0, len(tokens), BATCH):
        books += _req("POST", BOOKS, json=[{"token_id": t} for t in tokens[i:i + BATCH]])
    rec = {"run_ts": run_ts.isoformat(), "fetched_from": fetched_from.isoformat(),
           "fetched_to": datetime.now(timezone.utc).isoformat(), "game_id": game["game_id"],
           "kickoff_utc": game["kickoff_utc"].isoformat(), "slug": s,
           "events": events, "books": books}
    path = OUT / f"{run_ts:%Y-%m-%d}" / f"{run_ts:%Y%m%dT%H%M%S}_{s}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(rec, f)
    return str(path.relative_to(RAW)), len(books)


def snap(horizon: timedelta) -> list[str]:
    run_ts = datetime.now(timezone.utc)
    games = upcoming(run_ts, horizon)
    written = []
    for g in games.iter_rows(named=True):
        path, n = snap_game(g, run_ts)
        print(f"{g['game_id']}: {n} books, kickoff in "
              f"{(g['kickoff_utc'] - run_ts).total_seconds() / 3600:.1f} h")
        written.append(path)
    if not written:
        print(f"no games kicking off within {horizon}")
    return written


def plan(now: datetime, days: int) -> list[datetime]:
    games = upcoming(now - max(OFFSETS), timedelta(days=days) + max(OFFSETS))
    due = sorted({k - o for k in games["kickoff_utc"].unique().to_list() for o in OFFSETS})
    return [t for t in due if now <= t <= now + timedelta(days=days)]


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("snap")
    p.add_argument("--horizon", type=float, default=26.0, help="hours ahead to include")
    p.add_argument("--archive", action="store_true", help="commit the files to the raw-data branch")
    q = sub.add_parser("plan")
    q.add_argument("--days", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "snap":
        written = snap(timedelta(hours=a.horizon))
        if a.archive and written:
            from src.ingest.raw_release import upload_paths
            upload_paths(written, f"order-book snapshots {datetime.now(timezone.utc):%Y-%m-%dT%H:%M}Z",
                         branch=ARCHIVE_BRANCH)
    else:
        for t in plan(datetime.now(timezone.utc), a.days):
            print(f"{t:%a %Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()
