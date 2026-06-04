"""Sanity checks for the Poisson/Dixon-Coles layer."""
from __future__ import annotations

import numpy as np
import pytest

from worldcup.model.poisson import (
    expected_goals,
    scoreline_matrix,
    top_scorelines,
    wdl_from_matrix,
)


def test_matrix_is_proper_distribution():
    grid = scoreline_matrix(1.3, 1.1)
    assert grid.shape[0] == grid.shape[1]
    assert grid.min() >= 0.0
    assert grid.max() <= 1.0
    assert abs(float(grid.sum()) - 1.0) < 1e-6


def test_wdl_sums_to_one():
    grid = scoreline_matrix(1.4, 1.2)
    p_h, p_d, p_a = wdl_from_matrix(grid)
    assert abs(p_h + p_d + p_a - 1.0) < 1e-6


def test_favorite_wins_more_often():
    """If home has higher lambda, P(home win) > P(away win)."""
    grid = scoreline_matrix(2.5, 0.8)
    p_h, p_d, p_a = wdl_from_matrix(grid)
    assert p_h > p_a
    assert p_h > p_d


def test_symmetric_matchup_has_balanced_wdl():
    grid = scoreline_matrix(1.3, 1.3)
    p_h, p_d, p_a = wdl_from_matrix(grid)
    assert abs(p_h - p_a) < 1e-6


def test_dixon_coles_raises_low_scores():
    """DC correction should LIFT the 0-0 mass relative to plain independent Poisson."""
    from scipy.stats import poisson as sp_poisson
    lam_h, lam_a = 1.2, 1.1
    plain = sp_poisson.pmf(0, lam_h) * sp_poisson.pmf(0, lam_a)
    grid = scoreline_matrix(lam_h, lam_a)
    assert grid[0, 0] > plain


def test_expected_goals_close_to_lambda():
    lam_h, lam_a = 1.6, 0.9
    grid = scoreline_matrix(lam_h, lam_a)
    eh, ea = expected_goals(grid)
    # Should be very close (DC correction shifts things by <5%).
    assert abs(eh - lam_h) < 0.1
    assert abs(ea - lam_a) < 0.1


def test_top_scorelines_returns_k_sorted():
    grid = scoreline_matrix(1.5, 1.2)
    tops = top_scorelines(grid, k=5)
    assert len(tops) == 5
    probs = [p for _, _, p in tops]
    assert probs == sorted(probs, reverse=True)
