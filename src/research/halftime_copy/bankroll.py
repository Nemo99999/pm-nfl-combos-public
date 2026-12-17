"""$500 bankroll path simulation with position and daily-loss caps."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import polars as pl

from src.research.halftime_copy import BANKROLL0, TEST_WEEKS
from src.research.halftime_copy.copy_sim import load_sim
from src.research.halftime_copy.fair_value import attach_fv
from src.research.halftime_copy.filters import _apply, _base_exec
from src.research.halftime_copy.paths_util import HT_PROC, REPORTS, ensure_dirs


@dataclass
class RiskLimits:
    max_per_combo: float = 50.0
    max_per_game: float = 100.0
    max_open: float = 250.0
    max_daily_loss: float = 100.0


def _size(bankroll: float, method: str, edge: float, px: float) -> float:
    if method == "fixed_5":
        return 5.0
    if method == "fixed_10":
        return 10.0
    if method == "fixed_15":
        return 15.0
    if method == "pct_2":
        return 0.02 * bankroll
    if method == "pct_5":
        return 0.05 * bankroll
    if method == "frac_kelly":
        # half-Kelly with clipped edge; binary approx f* = edge / (1-p) rough → use edge/px
        edge_c = max(min(edge, 0.25), 0.0)
        f = 0.5 * edge_c / max(px, 0.05)
        return float(np.clip(f, 0, 0.1) * bankroll)
    return 10.0


def simulate_bankroll(
    trades: pl.DataFrame,
    method: str = "fixed_10",
    bank0: float = BANKROLL0,
    limits: RiskLimits | None = None,
) -> dict:
    lim = limits or RiskLimits()
    t = trades.sort("block_time")
    bank = bank0
    peak = bank0
    max_dd = 0.0
    open_risk = 0.0  # settle at next trade for path simplicity: 1-period hold to settlement assumed settled before next day
    # For combos, settlement is at game resolution — approximate by realizing PnL immediately scaled (research proxy)
    path = []
    daily_pnl: dict = {}
    streak_loss = 0
    max_streak = 0
    skipped = 0
    taken = 0
    util = []
    game_exp: dict[str, float] = {}
    for row in t.iter_rows(named=True):
        day = str(row["day"])
        if daily_pnl.get(day, 0.0) <= -lim.max_daily_loss:
            skipped += 1
            continue
        edge = float(row.get("edge_net_pp") or 0.0)
        px = float(row.get("buy_px") or row.get("copy_yes_px") or 0.5)
        stake = _size(bank, method, edge, px)
        stake = min(stake, lim.max_per_combo, bank * 0.2)
        gid = row.get("game_id")
        if game_exp.get(gid, 0.0) + stake > lim.max_per_game:
            skipped += 1
            continue
        if open_risk + stake > lim.max_open:
            skipped += 1
            continue
        if stake < 1.0 or bank < stake:
            skipped += 1
            continue
        # scale pnl from $100 sim
        base_stake = float(row["copy_stake"])
        pnl = float(row["copy_pnl"]) * (stake / base_stake)
        bank += pnl
        open_risk = 0.0  # immediate settlement proxy
        game_exp[gid] = game_exp.get(gid, 0.0) + stake
        daily_pnl[day] = daily_pnl.get(day, 0.0) + pnl
        taken += 1
        peak = max(peak, bank)
        max_dd = max(max_dd, (peak - bank) / peak if peak else 0.0)
        if pnl < 0:
            streak_loss += 1
            max_streak = max(max_streak, streak_loss)
        else:
            streak_loss = 0
        util.append(stake / bank0)
        path.append({"t": row["block_time"], "bank": bank, "pnl": pnl, "stake": stake})
    end = bank
    return {
        "method": method,
        "ending_bankroll": end,
        "net_profit": end - bank0,
        "roi": (end - bank0) / bank0,
        "max_drawdown": max_dd,
        "max_losing_streak": max_streak,
        "trades_taken": taken,
        "trades_skipped": skipped,
        "avg_utilization": float(np.mean(util)) if util else 0.0,
        "prob_lose_25pct": float(end < 0.75 * bank0),
        "prob_lose_50pct": float(end < 0.5 * bank0),
        "path_n": len(path),
        "min_bank": float(min([p["bank"] for p in path], default=bank0)),
    }


def run_bankroll_suite(cfg: dict, delay: int = 5, mode: str = "moderate_slip") -> pl.DataFrame:
    base = _base_exec(load_sim(), delay=delay, mode=mode)
    test = _apply(base.filter(pl.col("week").is_in(TEST_WEEKS)), cfg)
    rows = []
    for method in ("fixed_5", "fixed_10", "fixed_15", "pct_2", "pct_5", "frac_kelly"):
        rows.append(simulate_bankroll(test, method=method))
    out = pl.DataFrame(rows)
    ensure_dirs()
    out.write_csv(REPORTS / "bankroll_simulation.csv")
    return out


if __name__ == "__main__":
    pol = json.loads((HT_PROC / "frozen_policy.json").read_text())
    print(run_bankroll_suite(pol["cfg"], pol["delay"], pol["mode"]))
