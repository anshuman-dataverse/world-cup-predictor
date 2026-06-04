"""Baselines for the backtest leaderboard.

Each baseline maps (df, home, away, as_of_date) -> (p_home, p_draw, p_away).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from worldcup.features.elo import compute_ratings, rating_diff_to_win_prob, team_rating


def baseline_random(df, home, away, as_of_date) -> tuple[float, float, float]:
    """The dumbest baseline. 1/3 each. Matches a flat prior."""
    return (1 / 3, 1 / 3, 1 / 3)


def baseline_paul_octopus(df, home, away, as_of_date) -> tuple[float, float, float]:
    """Paul the Octopus = coin flip (binary). Re-express as 3-way: split equally W/L,
    drop draws on coin-flip (50/50 home or away). This is the math definition of his task."""
    return (0.5, 0.0, 0.5)


def baseline_always_favorite(
    df: pd.DataFrame, home: str, away: str, as_of_date
) -> tuple[float, float, float]:
    """Pick the higher-Elo team with high confidence; otherwise tilt slightly to home."""
    ratings = compute_ratings(df, as_of_date)
    r_h = team_rating(ratings, home)
    r_a = team_rating(ratings, away)
    if r_h > r_a:
        return (0.80, 0.10, 0.10)
    if r_h < r_a:
        return (0.10, 0.10, 0.80)
    return (0.40, 0.20, 0.40)


def baseline_elo_only(
    df: pd.DataFrame, home: str, away: str, as_of_date,
    *,
    draw_floor: float = 0.25,
) -> tuple[float, float, float]:
    """Elo-only: textbook 2-way win prob, then carve out a fixed draw band."""
    ratings = compute_ratings(df, as_of_date)
    diff = team_rating(ratings, home) - team_rating(ratings, away)
    p_h_raw = rating_diff_to_win_prob(diff)
    p_a_raw = 1.0 - p_h_raw
    # Re-allocate so total = 1 with a draw floor in the middle.
    p_h = p_h_raw * (1 - draw_floor)
    p_a = p_a_raw * (1 - draw_floor)
    return (p_h, draw_floor, p_a)


BASELINES = {
    "random": baseline_random,
    "paul_the_octopus": baseline_paul_octopus,
    "always_favorite": baseline_always_favorite,
    "elo_only": baseline_elo_only,
}

__all__ = ["BASELINES", "baseline_random", "baseline_paul_octopus",
           "baseline_always_favorite", "baseline_elo_only"]
