"""Role players must be chosen from earlier weeks only (no same-game lookahead)."""
import polars as pl

from src.models.correlations import role_players


def _ps(rows):
    return pl.DataFrame(rows, schema=["season", "week", "game_id", "team", "player_id", "position",
                                      "attempts", "carries", "targets"], orient="row")


def test_role_uses_only_prior_weeks():
    ps = _ps([
        (2025, 1, "g1", "AAA", "qb_a", "QB", 40, 0, 0),
        (2025, 1, "g1", "AAA", "qb_b", "QB", 2, 0, 0),
        # week 2: qb_b throws a lot *in this game*; the pre-game QB1 must still be qb_a
        (2025, 2, "g2", "AAA", "qb_a", "QB", 5, 0, 0),
        (2025, 2, "g2", "AAA", "qb_b", "QB", 60, 0, 0),
    ])
    r = role_players(ps).sort("week")
    assert r.filter(pl.col("game_id") == "g1")["qb1_id"][0] is None  # no history in week 1
    assert r.filter(pl.col("game_id") == "g2")["qb1_id"][0] == "qb_a"


def test_role_history_does_not_cross_seasons():
    ps = _ps([
        (2024, 17, "g0", "AAA", "qb_old", "QB", 40, 0, 0),
        (2025, 1, "g1", "AAA", "qb_new", "QB", 30, 0, 0),
    ])
    r = role_players(ps)
    assert r.filter(pl.col("game_id") == "g1")["qb1_id"][0] is None
