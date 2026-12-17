"""nflverse ingestion via nflreadpy.

Raw:    data/raw/nflverse/<table>/<season>.parquet   (as downloaded)
Output: data/processed/nfl_games.parquet            one row per game, kickoff in UTC

Past seasons are immutable once downloaded; the current season is re-downloaded on
`--refresh-current` because nflverse updates it weekly.

Run: python -m src.ingest.nflverse [--seasons 2018-2026] [--refresh-current] [--tables schedules]
"""
from __future__ import annotations

import argparse
from collections.abc import Callable

import nflreadpy as nfl
import polars as pl

from src.paths import PROCESSED, RAW

CURRENT_SEASON = 2026
TABLES: dict[str, Callable[[list[int]], pl.DataFrame]] = {
    "schedules": nfl.load_schedules,
    "pbp": nfl.load_pbp,
    "player_stats": nfl.load_player_stats,
    "rosters_weekly": nfl.load_rosters_weekly,
    "injuries": nfl.load_injuries,
    "depth_charts": nfl.load_depth_charts,
    "snap_counts": nfl.load_snap_counts,
}
GAMES_FROM = 2018  # nfl_games starts here; older raw schedules only warm up team ratings


def download(seasons: list[int], refresh_current: bool, tables: list[str] | None = None) -> None:
    for name, loader in TABLES.items():
        if tables and name not in tables:
            continue
        for season in seasons:
            out = RAW / "nflverse" / name / f"{season}.parquet"
            if out.exists() and not (refresh_current and season == CURRENT_SEASON):
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            loader([season]).write_parquet(out)
            print(f"nflverse {name} {season}")


def download_teams() -> None:
    out = RAW / "nflverse" / "teams.parquet"
    if not out.exists():
        nfl.load_teams().write_parquet(out)
        print("nflverse teams")


def build_games() -> pl.DataFrame:
    sched = pl.concat(
        [pl.read_parquet(p) for p in sorted((RAW / "nflverse" / "schedules").glob("*.parquet"))],
        how="diagonal_relaxed",
    ).filter(pl.col("season") >= GAMES_FROM)
    # nflverse gametime is local US/Eastern wall-clock time
    games = sched.with_columns(
        (pl.col("gameday") + " " + pl.col("gametime"))
        .str.to_datetime("%Y-%m-%d %H:%M")
        .dt.replace_time_zone("America/New_York")
        .dt.convert_time_zone("UTC")
        .alias("kickoff_utc")
    ).select(
        "game_id", "season", "game_type", "week", "gameday", "kickoff_utc",
        "home_team", "away_team", "home_score", "away_score", "result", "total", "overtime",
        "roof", "surface", "stadium_id", "stadium", "div_game",
        "home_moneyline", "away_moneyline", "spread_line", "total_line",
    )
    PROCESSED.mkdir(parents=True, exist_ok=True)
    games.write_parquet(PROCESSED / "nfl_games.parquet")
    return games


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default=f"2018-{CURRENT_SEASON}")
    ap.add_argument("--refresh-current", action="store_true")
    ap.add_argument("--tables", default=",".join(TABLES), help="comma-separated subset of TABLES")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seasons.split("-"))
    download(list(range(lo, hi + 1)), a.refresh_current, a.tables.split(","))
    download_teams()
    g = build_games()
    print(f"nfl_games: {g.height} games, seasons {g['season'].min()}-{g['season'].max()}")


if __name__ == "__main__":
    main()
