"""No-lookahead checks for leg prices used at trade time.

Unit tests use synthetic data; the data tests run on the built tables when present.
"""
from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from src.features.combo_table import PRICE_LAG, asof_leg_prices
from src.paths import PROCESSED

T0 = datetime(2026, 10, 25, 17, 0, tzinfo=timezone.utc)


def _prices(*points: tuple[int, float]) -> pl.DataFrame:
    return pl.DataFrame(
        {"clob_token_id": ["tok"] * len(points),
         "ts": [T0 + timedelta(seconds=s) for s, _ in points],
         "price": [p for _, p in points]}
    )


def _trade(seconds: int) -> pl.DataFrame:
    return pl.DataFrame({"clob_token_id": ["tok"], "block_time": [T0 + timedelta(seconds=seconds)]})


def test_price_inside_lag_window_is_not_used():
    # trade at +100s: the point at +60s is only 40s old -> must fall back to the +0s point
    out = asof_leg_prices(_trade(100), _prices((0, 0.40), (60, 0.55)))
    assert out["leg_price"][0] == 0.40


def test_price_exactly_one_lag_old_is_used():
    out = asof_leg_prices(_trade(120), _prices((0, 0.40), (60, 0.55)))
    assert out["leg_price"][0] == 0.55


def test_future_price_never_used():
    out = asof_leg_prices(_trade(30), _prices((600, 0.90)))
    assert out["leg_price"][0] is None


def test_prices_do_not_leak_across_tokens():
    p = _prices((0, 0.40)).vstack(
        pl.DataFrame({"clob_token_id": ["other"], "ts": [T0 + timedelta(seconds=90)], "price": [0.99]}))
    out = asof_leg_prices(_trade(300), p)
    assert out["leg_price"][0] == 0.40


LEGS = PROCESSED / "combo_trade_legs.parquet"
TRADES = PROCESSED / "combo_trades.parquet"


@pytest.mark.skipif(not LEGS.exists(), reason="combo tables not built")
def test_built_leg_prices_are_lagged():
    legs = pl.read_parquet(LEGS).drop_nulls("leg_price_ts")
    assert (legs["leg_price_ts"] <= legs["block_time"] - PRICE_LAG).all()


@pytest.mark.skipif(not TRADES.exists(), reason="combo tables not built")
def test_indep_fv_uses_only_leg_prices():
    legs = pl.read_parquet(LEGS)
    trades = pl.read_parquet(TRADES).drop_nulls("indep_fv")
    recomputed = legs.group_by("tx_hash", "settlement_idx").agg(pl.col("leg_price").product().alias("p"))
    j = trades.join(recomputed, on=["tx_hash", "settlement_idx"])
    assert j.height == trades.height
    assert ((j["indep_fv"] - j["p"]).abs() < 1e-12).all()


@pytest.mark.skipif(not TRADES.exists(), reason="combo tables not built")
def test_pnl_excludes_combos_with_unresolved_legs():
    from src.eval.baseline import load_universe, pnl

    p = pnl(load_universe())
    assert p["all_legs_resolved"].all()


ROLES = PROCESSED / "nfl_roles.parquet"


@pytest.mark.skipif(not ROLES.exists(), reason="roles not built")
def test_roles_use_only_games_before_kickoff():
    """cur_season_usage must equal usage summed over the player's earlier games that season."""
    from src.models.roles import _read

    roles = pl.read_parquet(ROLES).filter(pl.col("season") == 2026, pl.col("week") >= 3,
                                         pl.col("role").is_not_null()).sample(60, seed=0)
    ps = _read("player_stats").filter(pl.col("season") == 2026, pl.col("season_type") == "REG")
    for r in roles.iter_rows(named=True):
        prior = ps.filter(pl.col("player_id") == r["player_id"], pl.col("week") < r["week"])
        pos = r["pos_group"]
        u = (prior["attempts"] if pos == "QB" else
             prior["carries"] + prior["targets"] if pos == "RB" else prior["targets"])
        assert r["cur_season_usage"] == pytest.approx(float(u.fill_null(0).sum()))
