"""Map each NFL combo leg to a latent game variable and a tail.

Every supported leg is a threshold event on one variable in nfl_game_vars:
  moneyline / spreads            -> margin     (upper tail if the backed team is home, else lower)
  first_half_moneyline/_spreads  -> h1_margin
  totals / first_half_totals     -> total / h1_total            (Over upper, Under lower)
  team_totals / first_half_team_totals / team_touchdowns -> {side}_pts / {side}_h1_pts / {side}_tds
  player props                   -> {side}_{role}_{stat}        (Over/Yes upper, Under/No lower)
The leg's own price fixes where on the variable the threshold sits, so the line itself is not
needed. Players are matched by name to that game's pregame roster roles (src/models/roles.py);
players outside the role slots take the nearest slot (RB3+ -> RB2, WR4+ -> WR3, TE2+ -> TE1)
and are flagged. Anything else is unmapped and priced as independent of the other legs.

Output: data/processed/leg_map.parquet (one row per leg_position_id)
Run: python -m src.pricing.legs
"""
from __future__ import annotations

import re

import polars as pl

from src.models.game_vars import ROLE_STATS
from src.paths import PROCESSED, RAW

GAME_VARS = {"moneyline": "margin", "spreads": "margin", "first_half_moneyline": "h1_margin",
             "first_half_spreads": "h1_margin", "totals": "total", "first_half_totals": "h1_total"}
TEAM_VARS = {"team_totals": ("pts", r"^(.+?) Team Total"),
             "first_half_team_totals": ("h1_pts", r"^(.+?) 1H Team Total"),
             "team_touchdowns": ("tds", r"^(.+?) Total Touchdowns")}
PLAYER_STATS = {"passing_yards": "pass_yds", "passing_touchdowns": "pass_tds",
                "passing_completions": "completions", "passing_attempts": "attempts",
                "rushing_yards": "rush_yds", "receiving_yards": "rec_yds", "receptions": "receptions",
                "anytime_touchdowns": "td", "two_plus_touchdowns": "td"}
UPPER = {"Over", "Yes"}
LOWER = {"Under", "No"}
SLOT_FALLBACK = {"QB": "QB1", "RB": "RB2", "WR": "WR3", "TE": "TE1"}


def norm_name(s: str) -> str:
    s = re.sub(r"[.'’]", "", s.lower())
    s = re.sub(r"[-]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def team_lookup() -> dict[str, str]:
    # only franchises that play in the season being priced (the table also lists OAK, SD, STL)
    current = set(pl.read_parquet(PROCESSED / "nfl_games.parquet").filter(pl.col("season") == 2026)
                  .select(pl.concat_list("home_team", "away_team").explode())["home_team"].to_list())
    t = pl.read_parquet(RAW / "nflverse" / "teams.parquet").filter(pl.col("team_abbr").is_in(current))
    out = {}
    for r in t.iter_rows(named=True):
        out[r["team_nick"].lower()] = r["team_abbr"]
        out[r["team_abbr"].lower()] = r["team_abbr"]
    out.update({"la": "LA", "lar": "LA", "jac": "JAX", "wsh": "WAS"})
    return out


def map_legs() -> pl.DataFrame:
    legs = (pl.read_parquet(PROCESSED / "combo_trade_legs.parquet")
            .filter(pl.col("is_nfl")).unique("leg_position_id")
            .select("leg_position_id", "game_id", "sportsMarketType", "question", "outcome"))
    games = pl.read_parquet(PROCESSED / "nfl_games.parquet").select("game_id", "home_team", "away_team")
    roles = pl.read_parquet(PROCESSED / "nfl_roles.parquet").with_columns(
        pl.col("player_name").map_elements(norm_name, return_dtype=pl.Utf8).alias("name_key"))
    role_idx = {(r["game_id"], r["name_key"]): r for r in roles.iter_rows(named=True)}
    teams = team_lookup()
    gidx = {r["game_id"]: r for r in games.iter_rows(named=True)}

    out = []
    for leg in legs.iter_rows(named=True):
        row = {"leg_position_id": leg["leg_position_id"], "game_id": leg["game_id"],
               "var": None, "tail": None, "status": "unmapped_type", "role_approx": False}
        g = gidx.get(leg["game_id"])
        mt, q, oc = leg["sportsMarketType"], leg["question"] or "", leg["outcome"] or ""
        if g is None:
            row["status"] = "no_game"
        elif mt in GAME_VARS:
            row["var"] = GAME_VARS[mt]
            if row["var"].endswith("margin"):
                team = teams.get(oc.lower())
                if team in (g["home_team"], g["away_team"]):
                    row["tail"] = "upper" if team == g["home_team"] else "lower"
            else:
                row["tail"] = "upper" if oc in UPPER else "lower" if oc in LOWER else None
        elif mt in TEAM_VARS:
            stat, pat = TEAM_VARS[mt]
            m = re.match(pat, q)
            team = teams.get(m.group(1).lower()) if m else None
            if team in (g["home_team"], g["away_team"]):
                side = "home" if team == g["home_team"] else "away"
                row["var"] = f"{side}_{stat}"
                row["tail"] = "upper" if oc in UPPER else "lower" if oc in LOWER else None
        elif mt in PLAYER_STATS:
            r = role_idx.get((leg["game_id"], norm_name(q.split(":")[0])))
            if r is None:
                row["status"] = "player_not_found"
            else:
                role = r["role"] or SLOT_FALLBACK[r["pos_group"]]
                row["role_approx"] = r["role"] is None
                stat = PLAYER_STATS[mt]
                if stat in ROLE_STATS.get(role, []):
                    side = "home" if r["team"] == g["home_team"] else "away"
                    row["var"] = f"{side}_{role}_{stat}"
                    row["tail"] = "upper" if oc in UPPER else "lower" if oc in LOWER else None
                else:
                    row["status"] = "stat_not_modelled_for_role"
        if row["var"] and row["tail"]:
            row["status"] = "mapped"
        elif row["status"] == "unmapped_type" and mt in {**GAME_VARS, **TEAM_VARS}:
            row["status"] = "parse_failed"
        if row["status"] != "mapped":
            row["var"] = row["tail"] = None
        out.append(row)
    lm = pl.DataFrame(out)
    lm.write_parquet(PROCESSED / "leg_map.parquet")
    return lm


if __name__ == "__main__":
    lm = map_legs()
    print(lm.group_by("status").len().sort("len", descending=True))
    print(f"role_approx among mapped: {lm.filter(pl.col('status') == 'mapped')['role_approx'].sum()}")
