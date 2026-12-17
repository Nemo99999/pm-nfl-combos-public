"""Correlation-aware fair value for combos: Gaussian copula over same-game legs.

For each combo, legs are grouped by game (legs in different games are independent). Within a
game every mapped leg is a tail event on one latent standard-normal variable (src/pricing/legs.py):
an upper-tail leg priced p is Z > Phi^-1(1 - p), a lower-tail leg is Z < Phi^-1(p). Legs on the
same variable are intersected exactly (e.g. moneyline + spread on the same team -> min of the
two; a team and the opponent's spread -> an interval). The game's joint probability is the
multivariate-normal probability of that box under the latent correlation matrix
(src/models/latent_corr.py), with off-diagonals shrunk by lambda:
    Sigma = lambda * R + (1 - lambda) * I.
Unmapped legs enter as independent factors. lambda = 0 reproduces the independence value.

Leg probabilities are the legs' own market mids >= 60 s before the trade (combo_trade_legs).

Output: data/processed/combo_fair_values.parquet  (tx_hash, settlement_idx, corr_fv_<lambda>...)
Run: python -m src.pricing.copula
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import numpy as np
import polars as pl
from scipy.stats import multivariate_normal, norm

from src.models.latent_corr import load_matrix
from src.paths import PROCESSED

KEY = ["tx_hash", "settlement_idx"]
P_CLIP = 1e-4
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]


class CopulaPricer:
    def __init__(self, names: list[str], matrix: np.ndarray):
        self.idx = {n: i for i, n in enumerate(names)}
        self.R = matrix

    def box(self, legs: list[tuple[str, str, float]]) -> dict[str, list[float]]:
        """Intersect legs on the same variable: var -> [lo, hi] in latent z-space."""
        b: dict[str, list[float]] = defaultdict(lambda: [-np.inf, np.inf])
        for var, tail, p in legs:
            p = min(max(p, P_CLIP), 1 - P_CLIP)
            if tail == "upper":
                b[var][0] = max(b[var][0], norm.ppf(1 - p))
            else:
                b[var][1] = min(b[var][1], norm.ppf(p))
        return dict(b)

    @lru_cache(maxsize=200_000)
    def _box_prob(self, key: tuple, lam: float) -> float:
        vars_ = [k[0] for k in key]
        lo = np.array([k[1] for k in key])
        hi = np.array([k[2] for k in key])
        if np.any(lo >= hi):
            return 0.0  # contradictory legs
        if len(vars_) == 1:
            return float(norm.cdf(hi[0]) - norm.cdf(lo[0]))
        ix = [self.idx[v] for v in vars_]
        sub = self.R[np.ix_(ix, ix)]
        cov = lam * sub + (1 - lam) * np.eye(len(ix))
        p = multivariate_normal.cdf(hi, mean=np.zeros(len(ix)), cov=cov, lower_limit=lo,
                                    rng=np.random.default_rng(0))
        return float(min(max(p, 0.0), 1.0))

    def game_prob(self, legs: list[tuple[str, str, float]], lam: float) -> float:
        b = self.box(legs)
        key = tuple(sorted((v, round(lo, 9), round(hi, 9)) for v, (lo, hi) in b.items()))
        return self._box_prob(key, lam)

    def combo_prob(self, legs: list[dict], lam: float) -> float:
        """legs: dicts with game_id, var (None if unmapped), tail, p."""
        prob = 1.0
        by_game: dict[str, list] = defaultdict(list)
        for leg in legs:
            if leg["var"] is None:
                prob *= leg["p"]
            else:
                by_game[leg["game_id"]].append((leg["var"], leg["tail"], leg["p"]))
        for g_legs in by_game.values():
            prob *= self.game_prob(g_legs, lam)
        return prob


def trade_legs() -> pl.DataFrame:
    legs = pl.read_parquet(PROCESSED / "combo_trade_legs.parquet").select(
        *KEY, "leg_position_id", "game_id", "leg_price", "is_nfl")
    lm = pl.read_parquet(PROCESSED / "leg_map.parquet").select("leg_position_id", "var", "tail", "status")
    return legs.join(lm, on="leg_position_id", how="left")


def build(lambdas=LAMBDAS) -> pl.DataFrame:
    names, R = load_matrix()
    pricer = CopulaPricer(names, R)
    trades = pl.read_parquet(PROCESSED / "combo_trades.parquet").filter(
        pl.col("nfl_class") == "all_nfl", pl.col("indep_fv").is_not_null()).select(KEY)
    tl = trade_legs().join(trades, on=KEY, how="inner")
    rows = []
    for (tx, si), g in tl.group_by(KEY):
        legs = [{"game_id": r["game_id"], "var": r["var"], "tail": r["tail"], "p": r["leg_price"]}
                for r in g.iter_rows(named=True)]
        row = {"tx_hash": tx, "settlement_idx": si,
               "n_unmapped_legs": sum(leg["var"] is None for leg in legs)}
        for lam in lambdas:
            row[f"corr_fv_{lam:g}"] = pricer.combo_prob(legs, lam)
        rows.append(row)
    out = pl.DataFrame(rows)
    out.write_parquet(PROCESSED / "combo_fair_values.parquet")
    return out


if __name__ == "__main__":
    fv = build()
    print(f"combo_fair_values: {fv.height} trades, lambdas {LAMBDAS}, "
          f"trades with unmapped legs {(fv['n_unmapped_legs'] > 0).sum()}")
