"""Shadow-maker fill rules, P&L arithmetic and train/test separation (synthetic data)."""
from datetime import datetime, timezone

import polars as pl
import pytest

from src.backtest.shadow_maker import Spread, choose_spread, simulate

T = datetime(2026, 10, 25, 12, tzinfo=timezone.utc)


def _req(fv: float, settle: float, shares: float = 100.0) -> pl.DataFrame:
    return pl.DataFrame({
        "tx_hash": ["0x1"], "settlement_idx": [0], "block_time": [T], "week": [5],
        "last_kickoff": [T], "game_ids": [["g1"]], "n_legs": [2], "same_game": [False],
        "shares": [shares], "yes_price": [0.571], "fv": [fv], "yes_settlement": [settle]})


def _fills(*stack: tuple[float, float]) -> pl.DataFrame:
    """(shares, maker YES-equivalent price) per maker fill."""
    return pl.DataFrame({"tx_hash": ["0x1"] * len(stack), "settlement_idx": [0] * len(stack),
                         "fill_shares": [s for s, _ in stack], "maker_yes": [p for _, p in stack]})


STACK = _fills((60.0, 0.570), (40.0, 0.575))


def test_rule_a_takes_only_worse_quotes():
    # quote 0.5725 beats the 0.575 fill only
    res = simulate(_req(0.5625, 0.0), STACK, Spread("additive", 0.01), "A", 0.0)
    assert res["won_shares"][0] == pytest.approx(40.0)
    assert res["pnl"][0] == pytest.approx(40.0 * 0.5725)


def test_rule_a_takes_whole_stack_when_cheaper_than_all():
    res = simulate(_req(0.5625, 1.0), STACK, Spread("additive", 0.005), "A", 0.0)
    assert res["won_shares"][0] == pytest.approx(100.0)
    assert res["pnl"][0] == pytest.approx(100.0 * (0.5675 - 1.0))  # combo hit: we lose


def test_rule_b_all_or_nothing():
    lose = simulate(_req(0.5625, 0.0), STACK, Spread("additive", 0.01), "B", 0.0)
    win = simulate(_req(0.5625, 0.0), STACK, Spread("additive", 0.005), "B", 0.0)
    assert lose["won_shares"][0] == 0.0
    assert win["won_shares"][0] == pytest.approx(100.0)


def test_min_improvement_and_ties():
    tie = simulate(_req(0.565, 0.0), STACK, Spread("additive", 0.005), "A", 0.0)  # quote 0.570
    assert tie["won_shares"][0] == pytest.approx(40.0)  # tie at 0.570 does not displace
    tick = simulate(_req(0.5625, 0.0), STACK, Spread("additive", 0.005), "A", 0.003)
    assert tick["won_shares"][0] == pytest.approx(40.0)  # 0.570 is only 0.0025 worse


def test_per_leg_spread_compounds():
    q = pl.select(Spread("per_leg", 0.01).quote(pl.lit(0.5), pl.lit(3))).item()
    assert q == pytest.approx(0.5 * 1.01 ** 3)


def test_all_rfq_pnl_uses_full_size():
    res = simulate(_req(0.5625, 0.0), STACK, Spread("additive", 0.01), "A", 0.0)
    assert res["pnl_all"][0] == pytest.approx(100.0 * 0.5725)


def test_spread_choice_sees_only_rows_given():
    rows = [{"spread": "a", "pnl": 10.0, "roi_on_capital": 0.1},
            {"spread": "b", "pnl": 5.0, "roi_on_capital": 0.5}]
    assert choose_spread(rows) == "a"


def _won(rows):
    """rows: (block_time offset hours, game_ids, won_shares, quote, last_kickoff offset hours)."""
    from datetime import timedelta
    return pl.DataFrame({
        "tx_hash": [f"0x{i}" for i in range(len(rows))], "settlement_idx": [0] * len(rows),
        "block_time": [T + timedelta(hours=r[0]) for r in rows], "game_ids": [r[1] for r in rows],
        "won_shares": [r[2] for r in rows], "quote": [r[3] for r in rows],
        "last_kickoff": [T + timedelta(hours=r[4]) for r in rows],
        "yes_settlement": [0.0] * len(rows), "shares": [r[2] for r in rows]})


def test_per_request_cap_limits_capital_at_risk():
    from src.backtest.shadow_maker import apply_caps
    out = apply_caps(_won([(0, ["g1"], 2000.0, 0.5, 10)]), 500.0, None, 4)
    assert out["capital"][0] == pytest.approx(500.0)
    assert out["won_shares"][0] == pytest.approx(1000.0)


def test_per_game_cap_counts_open_positions_and_releases_them():
    from src.backtest.shadow_maker import apply_caps
    rows = [(0, ["g1"], 8000.0, 0.5, 10),        # 4,000 at risk on g1
            (1, ["g1", "g2"], 8000.0, 0.5, 10),  # only 1,000 left on g1
            (20, ["g1"], 8000.0, 0.5, 30)]       # earlier positions closed (kickoff 10 + 4 h)
    out = apply_caps(_won(rows), None, 5000.0, 4)
    assert out["capital"].to_list() == pytest.approx([4000.0, 1000.0, 4000.0])
