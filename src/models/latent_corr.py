"""Gaussian-copula correlation matrix over the game variables in nfl_game_vars.

rho_ij = sin(pi * tau_ij / 2), Kendall's tau-b over games with both variables observed (pairwise),
using completed seasons only (default 2018-2025: nothing from the 2026 evaluation season).
Games enter twice, once from each side (src.models.game_vars.mirrored), so home/away estimates
are symmetric. The full matrix is repaired to the nearest positive-definite correlation matrix.

Output: data/processed/latent_corr.parquet (var_a, var_b, tau, rho, n) and
        data/processed/latent_corr_matrix.parquet (square, PSD-repaired, rows/cols = variables)
Run: python -m src.models.latent_corr
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats

from src.models.game_vars import mirrored
from src.paths import PROCESSED

SEASONS = range(2018, 2026)
META = ("game_id", "season", "week", "home_team", "away_team")


def nearest_corr(m: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Clip eigenvalues to eps and rescale to unit diagonal."""
    w, v = np.linalg.eigh((m + m.T) / 2)
    m2 = v @ np.diag(np.clip(w, eps, None)) @ v.T
    d = np.sqrt(np.diag(m2))
    m2 = m2 / np.outer(d, d)
    np.fill_diagonal(m2, 1.0)
    return m2


def variables(gv: pl.DataFrame) -> list[str]:
    return [c for c in gv.columns if c not in META]


def build(seasons=SEASONS) -> tuple[list[str], np.ndarray]:
    gv = pl.read_parquet(PROCESSED / "nfl_game_vars.parquet").filter(pl.col("season").is_in(list(seasons)))
    gv = mirrored(gv)
    names = variables(gv)
    data = {c: gv[c].cast(pl.Float64).to_numpy() for c in names}
    k = len(names)
    rho = np.eye(k)
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            x, y = data[names[i]], data[names[j]]
            ok = ~(np.isnan(x) | np.isnan(y))
            tau = stats.kendalltau(x[ok], y[ok]).statistic if ok.sum() > 30 else 0.0
            tau = 0.0 if np.isnan(tau) else float(tau)
            r = math.sin(math.pi * tau / 2)
            rho[i, j] = rho[j, i] = r
            rows.append({"var_a": names[i], "var_b": names[j], "tau": tau, "rho": r, "n": int(ok.sum())})
    fixed = nearest_corr(rho)
    pl.DataFrame(rows).write_parquet(PROCESSED / "latent_corr.parquet")
    pl.DataFrame({n: fixed[:, i] for i, n in enumerate(names)}).with_columns(
        pl.Series("var", names)).write_parquet(PROCESSED / "latent_corr_matrix.parquet")
    return names, fixed


def load_matrix() -> tuple[list[str], np.ndarray]:
    m = pl.read_parquet(PROCESSED / "latent_corr_matrix.parquet")
    names = m["var"].to_list()
    return names, m.select(names).to_numpy()


if __name__ == "__main__":
    names, m = build()
    raw = pl.read_parquet(PROCESSED / "latent_corr.parquet")
    print(f"latent_corr: {len(names)} variables, max |repair change| "
          f"{np.abs(m - np.eye(len(names)) - 0).max():.3f}")
    with pl.Config(tbl_rows=20, float_precision=3):
        print(raw.sort(pl.col("rho").abs(), descending=True).head(15))
