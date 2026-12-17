"""NBA schedule and play-by-play (ESPN, via sportsdataverse) for the break-window copy study.

ESPN's play-by-play carries a `wallclock` (UTC) on every play, which dates quarter ends, halftime
and timeouts; the schedule gives each game's start time and team abbreviations. sportsdataverse
republishes both as Parquet on GitHub releases (refreshed during the season). Season label =
the year the season ends (2026-27 -> 2027).

Raw:  data/raw/nba/pbp_<season>.parquet, data/raw/nba/schedule_<season>.parquet (untouched)
Run:  python -m src.ingest.nba_espn [--season 2027]
"""
from __future__ import annotations

import argparse

import requests

from src.paths import RAW

BASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
FILES = {"pbp": "espn_nba_pbp/play_by_play_{s}.parquet", "schedule": "espn_nba_schedules/nba_schedule_{s}.parquet"}
OUT = RAW / "nba"


def download(season: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, path in FILES.items():
        r = requests.get(f"{BASE}/{path.format(s=season)}", timeout=300)
        r.raise_for_status()
        (OUT / f"{name}_{season}.parquet").write_bytes(r.content)
        print(f"nba {name} {season}: {len(r.content) / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2027)
    download(ap.parse_args().season)
