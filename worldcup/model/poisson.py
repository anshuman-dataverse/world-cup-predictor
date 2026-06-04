"""Bivariate Poisson with Dixon-Coles low-score correction.

Given expected goals (lambda_home, lambda_away), build a (MAX_GOALS+1) x (MAX_GOALS+1)
scoreline probability matrix. The DC correction nudges low-score cells to better fit
the empirical excess of 0-0, 1-0, 0-1, and 1-1 results.

References
----------
Dixon & Coles (1997), "Modelling Association Football Scores and Inefficiencies in
the Football Betting Market," Applied Statistics 46(2): 265-280.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson

from worldcup.config import DIXON_COLES_RHO, MAX_GOALS


def _dc_tau(home_goals: int, away_goals: int, lam_h: float, lam_a: float, rho: float) -> float:
    """Dixon-Coles correction factor for low-score cells (everything else returns 1.0)."""
    if home_goals == 0 and away_goals == 0:
        return 1.0 - lam_h * lam_a * rho
    if home_goals == 0 and away_goals == 1:
        return 1.0 + lam_h * rho
    if home_goals == 1 and away_goals == 0:
        return 1.0 + lam_a * rho
    if home_goals == 1 and away_goals == 1:
        return 1.0 - rho
    return 1.0


def scoreline_matrix(
    lam_home: float,
    lam_away: float,
    *,
    max_goals: int = MAX_GOALS,
    rho: float = DIXON_COLES_RHO,
) -> np.ndarray:
    """Return a (max_goals+1) x (max_goals+1) probability matrix over scorelines.

    rows = home goals, cols = away goals.
    """
    lam_home = max(float(lam_home), 1e-6)
    lam_away = max(float(lam_away), 1e-6)
    ph = poisson.pmf(np.arange(max_goals + 1), mu=lam_home)
    pa = poisson.pmf(np.arange(max_goals + 1), mu=lam_away)
    grid = np.outer(ph, pa)

    # Apply DC correction to the 4 low-score cells.
    for hg in (0, 1):
        for ag in (0, 1):
            grid[hg, ag] *= _dc_tau(hg, ag, lam_home, lam_away, rho)

    # Renormalize (DC adjustment leaks a tiny amount of mass).
    grid = grid / grid.sum()
    return grid


def wdl_from_matrix(grid: np.ndarray) -> tuple[float, float, float]:
    """Return (P(home win), P(draw), P(away win)) from a scoreline matrix."""
    n = grid.shape[0]
    p_home = float(np.tril(grid, -1).sum())
    p_draw = float(np.trace(grid))
    p_away = float(np.triu(grid, 1).sum())
    # tiny renorm guard
    total = p_home + p_draw + p_away
    return p_home / total, p_draw / total, p_away / total


def top_scorelines(grid: np.ndarray, k: int = 5) -> list[tuple[int, int, float]]:
    """Return the top-k most likely scorelines."""
    flat = grid.flatten()
    idx = np.argsort(-flat)[:k]
    n = grid.shape[1]
    return [(int(i // n), int(i % n), float(flat[i])) for i in idx]


def expected_goals(grid: np.ndarray) -> tuple[float, float]:
    """Expected goals for home and away from the scoreline grid."""
    n = grid.shape[0]
    rng = np.arange(n)
    eh = float((grid.sum(axis=1) * rng).sum())
    ea = float((grid.sum(axis=0) * rng).sum())
    return eh, ea


__all__ = [
    "scoreline_matrix",
    "wdl_from_matrix",
    "top_scorelines",
    "expected_goals",
]
