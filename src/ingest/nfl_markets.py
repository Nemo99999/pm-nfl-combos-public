"""Catalogue of every Polymarket single-game NFL market (game lines and player props).

For each game in `nfl_games` (season `SEASON`), the Gamma events `nfl-<away>-<home>-<UTC date>`
(game lines and other game markets) and `...-player-props` are fetched. Events of finished,
fully resolved games are final and fetched once; others are refetched on every run because
new lines are listed up to kickoff.

Raw:    data/raw/polymarket/nfl_events/<slug>.json   (Gamma response, untouched)
Output: data/processed/nfl_markets.parquet   one row per outcome token:
        game_id, week, kickoff_utc, family (game|props), market_type, question, line,
        player (props), condition_id, token_id, outcome, outcome_idx, final_price, volume,
        fee_rate (taker rate from `feeSchedule`, fixed at listing; 0 if fees disabled)
Run: python -m src.ingest.nfl_markets
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import polars as pl

from src.ingest.polymarket_markets import GAMMA_API, _get
from src.paths import PROCESSED, RAW

SEASON = 2026
FAMILIES = {"": "game", "-player-props": "props"}
RAW_DIR = RAW / "polymarket" / "nfl_events"


def slug(away: str, home: str, kickoff: datetime) -> str:
    return f"nfl-{away.lower()}-{home.lower()}-{kickoff:%Y-%m-%d}"


def _json(x):
    return json.loads(x) if isinstance(x, str) else x


def _final(event: list) -> bool:
    return bool(event) and all(m.get("umaResolutionStatus") == "resolved" for m in event[0]["markets"])


def fetch(games: pl.DataFrame) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    for g in games.iter_rows(named=True):
        for suf in FAMILIES:
            path = RAW_DIR / f"{slug(g['away_team'], g['home_team'], g['kickoff_utc'])}{suf}.json"
            if path.exists() and (_final(json.loads(path.read_text())) or g["kickoff_utc"] > now
                                  and path.stat().st_mtime > now.timestamp() - 3600):
                continue
            path.write_text(json.dumps(_get(f"{GAMMA_API}/events", {"slug": path.stem})))


def build(games: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for g in games.iter_rows(named=True):
        base = slug(g["away_team"], g["home_team"], g["kickoff_utc"])
        for suf, family in FAMILIES.items():
            path = RAW_DIR / f"{base}{suf}.json"
            ev = json.loads(path.read_text()) if path.exists() else []
            for m in (ev[0]["markets"] if ev else []):
                tokens = _json(m.get("clobTokenIds")) or []
                outcomes = _json(m.get("outcomes")) or []
                finals = _json(m.get("outcomePrices")) or []
                q = m.get("question") or ""
                for i, tok in enumerate(tokens):
                    rows.append({
                        "game_id": g["game_id"], "week": g["week"], "kickoff_utc": g["kickoff_utc"],
                        "family": family, "market_type": m.get("sportsMarketType"), "question": q,
                        "line": m.get("line"),
                        "player": q.split(":")[0] if family == "props" and ":" in q else None,
                        "condition_id": m["conditionId"], "token_id": str(tok),
                        "outcome": outcomes[i] if i < len(outcomes) else None, "outcome_idx": i,
                        "final_price": float(finals[i]) if i < len(finals) else None,
                        "resolved": m.get("umaResolutionStatus") == "resolved",
                        "fee_rate": (float((m.get("feeSchedule") or {}).get("rate"))
                                     if m.get("feesEnabled") and (m.get("feeSchedule") or {}).get("rate") is not None
                                     else 0.0 if m.get("feesEnabled") is False else None),
                        "volume": float(m.get("volumeNum") or 0.0),
                    })
    return pl.DataFrame(rows, infer_schema_length=None)


def run() -> None:
    games = pl.read_parquet(PROCESSED / "nfl_games.parquet").filter(pl.col("season") == SEASON)
    fetch(games)
    mk = build(games)
    mk.write_parquet(PROCESSED / "nfl_markets.parquet")
    print(f"nfl_markets: {mk.height} tokens, {mk['condition_id'].n_unique()} markets, "
          f"{mk['game_id'].n_unique()} games")


if __name__ == "__main__":
    run()
