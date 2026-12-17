"""Stadium coordinates (Wikipedia) and kickoff weather (Open-Meteo archive).

Stadiums: every (stadium_id, stadium name) in nflverse schedules. Coordinates come from the
Wikipedia API (`prop=coordinates`, `redirects=1`, so former stadium names resolve to the
current article). Names that do not resolve are listed in WIKI_TITLE_OVERRIDES with the
article title used; each override is a title, never a coordinate.

Weather: Open-Meteo archive API, hourly, per stadium and season, only for stadiums that host
games with an open-air roof value (outdoors/open, or missing). Kickoff weather = the hour
containing kickoff (UTC). Open-Meteo's archive lags real time by several days, so the latest
games may have no weather yet.

Raw:    data/raw/wikipedia/coordinates.json, data/raw/openmeteo/<stadium_id>_<season>.json
Output: data/processed/stadiums.parquet, data/processed/game_weather.parquet
Run: python -m src.ingest.weather
"""
from __future__ import annotations

import json
import time
from datetime import date

import polars as pl
import requests

from src.paths import PROCESSED, RAW

HEADERS = {"User-Agent": "pm-nfl-combos research (university course project)"}
WIKI = "https://en.wikipedia.org/w/api.php"
METEO = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "relative_humidity_2m", "precipitation", "snowfall",
          "wind_speed_10m", "wind_gusts_10m"]
# nflverse name -> Wikipedia article title, for names that are not article titles/redirects
WIKI_TITLE_OVERRIDES: dict[str, str] = {
    "Tottenham Stadium": "Tottenham Hotspur Stadium",
    "FC Bayern Munich Stadium": "Allianz Arena",
    "Nissan Stadium": "Nissan Stadium (Nashville)",  # bare title is a disambiguation page
    "Bernabeu": "Bernabéu (stadium)",  # bare title is a disambiguation page
}
OPEN_ROOFS = {"outdoors", "open", None}


def _get(url: str, params: dict) -> dict:
    delay = 5.0
    for _ in range(8):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=60)
        except requests.RequestException:  # dropped connections through the proxy
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code not in (429, 500, 502, 503, 504):
            raise RuntimeError(f"{url}: {r.status_code} {r.text[:200]}")
        time.sleep(delay)
        delay = min(delay * 2, 120)
    raise RuntimeError(f"{url}: failed after retries")


def stadium_coordinates(names: list[str]) -> dict[str, dict]:
    path = RAW / "wikipedia" / "coordinates.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    todo = [n for n in names if n not in cache or cache[n].get("lat") is None]
    for i in range(0, len(todo), 50):
        chunk = todo[i : i + 50]
        titles = [WIKI_TITLE_OVERRIDES.get(n, n) for n in chunk]
        # coprimary=all: many stadium articles carry their coordinate only in the infobox
        res = _get(WIKI, {"action": "query", "prop": "coordinates|pageprops", "titles": "|".join(titles),
                          "coprimary": "all", "colimit": "max", "redirects": 1,
                          "format": "json", "formatversion": 2})
        q = res["query"]
        norm = {x["from"]: x["to"] for x in q.get("normalized", [])}
        redir = {x["from"]: x["to"] for x in q.get("redirects", [])}
        pages = {p["title"]: p for p in q["pages"]}
        for name, title in zip(chunk, titles):
            final = redir.get(norm.get(title, title), norm.get(title, title))
            page = pages.get(final, {})
            if "disambiguation" in (page.get("pageprops") or {}):
                page = {}  # never take coordinates from a disambiguation page
            cs = page.get("coordinates") or [{}]
            coords = next((c for c in cs if c.get("primary")), cs[0])
            if len(cs) > 1 and not any(c.get("primary") for c in cs):
                print(f"warning: {final} has {len(cs)} non-primary coordinates; using the first")
            cache[name] = {"query_title": title, "article": final if page and "missing" not in page else None,
                           "lat": coords.get("lat"), "lon": coords.get("lon")}
        time.sleep(2)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=1))
    return cache


def build_stadiums() -> pl.DataFrame:
    g = pl.read_parquet(PROCESSED / "nfl_games.parquet")
    s = g.group_by("stadium_id", "stadium").agg(
        pl.len().alias("games"), pl.col("season").min().alias("first_season"),
        pl.col("season").max().alias("last_season"),
        pl.col("roof").unique().sort().alias("roof_values"))
    coords = stadium_coordinates(sorted(s["stadium"].to_list()))
    s = s.with_columns(
        pl.col("stadium").map_elements(lambda n: coords[n]["article"], return_dtype=pl.Utf8).alias("wiki_article"),
        pl.col("stadium").map_elements(lambda n: coords[n]["lat"], return_dtype=pl.Float64).alias("lat"),
        pl.col("stadium").map_elements(lambda n: coords[n]["lon"], return_dtype=pl.Float64).alias("lon"),
    ).sort("stadium_id", "first_season")
    s.write_parquet(PROCESSED / "stadiums.parquet")
    return s


def fetch_weather(stadiums: pl.DataFrame) -> None:
    g = pl.read_parquet(PROCESSED / "nfl_games.parquet").filter(pl.col("kickoff_utc").is_not_null())
    needed = (
        g.filter(pl.col("roof").is_null() | pl.col("roof").is_in(["outdoors", "open"]))
        .join(stadiums.select("stadium_id", "stadium", "lat", "lon"), on=["stadium_id", "stadium"])
        .drop_nulls("lat")
        .group_by("stadium_id", "season", "lat", "lon")
        .agg(pl.col("kickoff_utc").min().alias("lo"), pl.col("kickoff_utc").max().alias("hi"))
    )
    out_dir = RAW / "openmeteo"
    out_dir.mkdir(parents=True, exist_ok=True)
    today = date.today()
    for r in needed.iter_rows(named=True):
        path = out_dir / f"{r['stadium_id']}_{r['season']}.json"
        if r["lo"].date() > today:
            continue  # every game of this stadium-season is still in the future
        end = min(r["hi"].date(), today)
        if path.exists() and json.loads(path.read_text()).get("end_date") >= end.isoformat():
            continue
        res = _get(METEO, {"latitude": r["lat"], "longitude": r["lon"],
                           "start_date": r["lo"].date().isoformat(), "end_date": end.isoformat(),
                           "hourly": ",".join(HOURLY), "timezone": "GMT"})
        res["end_date"] = end.isoformat()
        path.write_text(json.dumps(res))
        print(f"weather {r['stadium_id']} {r['season']}")
        time.sleep(1)


def build_game_weather() -> pl.DataFrame:
    frames = []
    for path in sorted((RAW / "openmeteo").glob("*.json")):
        sid = path.stem.rsplit("_", 1)[0]
        h = json.loads(path.read_text())["hourly"]
        frames.append(pl.DataFrame({"stadium_id": sid, **h}))
    w = (pl.concat(frames)
         .with_columns(pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M", time_zone="UTC").alias("hour"))
         .drop("time").unique(["stadium_id", "hour"]))
    g = pl.read_parquet(PROCESSED / "nfl_games.parquet").select(
        "game_id", "stadium_id", "roof", "kickoff_utc",
        pl.col("kickoff_utc").dt.truncate("1h").alias("hour"))
    gw = g.join(w, on=["stadium_id", "hour"], how="left").with_columns(
        (pl.col("roof").is_null() | pl.col("roof").is_in(["outdoors", "open"])).alias("weather_exposed"))
    gw.write_parquet(PROCESSED / "game_weather.parquet")
    return gw


def main() -> None:
    s = build_stadiums()
    missing = s.filter(pl.col("lat").is_null())
    with pl.Config(tbl_rows=80, fmt_str_lengths=45):
        print(s.select("stadium_id", "stadium", "wiki_article", "lat", "lon", "roof_values"))
    if missing.height:
        print(f"{missing.height} stadium names without coordinates: {missing['stadium'].to_list()}")
    fetch_weather(s)
    gw = build_game_weather()
    exp = gw.filter(pl.col("weather_exposed"))
    print(f"game_weather: {gw.height} games, open-air {exp.height}, "
          f"with weather {exp['temperature_2m'].is_not_null().sum()}")


if __name__ == "__main__":
    main()
