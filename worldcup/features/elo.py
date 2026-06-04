"""Rolling international-football Elo ratings.

Conventions
-----------
* All ratings are computed from matches **strictly before** ``as_of_date``.
* Margin-of-victory adjustment (FIFA-style): K is scaled by a goal-diff factor.
* Home advantage is applied as a rating bump to the home side **at prediction time**,
  not stored on the rating itself.
* Friendlies are downweighted (K * 0.5) — they're noisy and shouldn't move ratings
  as much as competitive fixtures. World Cup proper gets K * 1.5.

Functions
---------
- ``compute_ratings(df, as_of_date)`` -> dict[team, rating]
- ``expected_score(rating_a, rating_b, home_adv)`` -> float in (0, 1)
- ``rating_diff_to_win_prob(diff)`` -> float, the textbook Elo win probability
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

import pandas as pd

from worldcup.config import ELO_HOME_ADVANTAGE, ELO_INIT, ELO_K


def _tournament_weight(tournament: str) -> float:
    """K-factor multiplier by competition importance."""
    t = (tournament or "").lower()
    if t == "fifa world cup":
        return 1.5
    if "world cup" in t or "qualif" in t:
        return 1.25
    if "uefa euro" in t or "copa am" in t or "afcon" in t or "africa cup" in t:
        return 1.25
    if "friendly" in t:
        return 0.5
    return 1.0


def _mov_multiplier(goal_diff: int) -> float:
    """Margin-of-victory multiplier (clamped). Mirrors FIFA's published formula."""
    g = abs(goal_diff)
    if g <= 1:
        return 1.0
    if g == 2:
        return 1.5
    return (11.0 + g) / 8.0  # smooth growth for big wins


def expected_score(rating_a: float, rating_b: float, home_adv: float = 0.0) -> float:
    """Probability that A beats B given ratings (with optional home-advantage bump to A)."""
    diff = (rating_a + home_adv) - rating_b
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def rating_diff_to_win_prob(diff: float) -> float:
    """Textbook Elo: P(A beats B) given rating_A - rating_B."""
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def compute_ratings(
    df: pd.DataFrame,
    as_of_date: datetime | pd.Timestamp,
    *,
    init: float = ELO_INIT,
    k: float = ELO_K,
    home_advantage: float = ELO_HOME_ADVANTAGE,
) -> dict[str, float]:
    """Compute Elo ratings using only matches strictly before ``as_of_date``.

    Returns a dict mapping team name -> rating. Unseen teams default to ``init``.
    """
    as_of = pd.Timestamp(as_of_date)
    past = df.loc[df["date"] < as_of].sort_values("date")

    ratings: dict[str, float] = {}

    for row in past.itertuples(index=False):
        h, a = row.home_team, row.away_team
        rh = ratings.get(h, init)
        ra = ratings.get(a, init)

        # Home advantage only when not played on neutral ground.
        ha = 0.0 if getattr(row, "neutral", False) else home_advantage

        # Actual result for home side.
        if row.home_score > row.away_score:
            actual_h = 1.0
        elif row.home_score < row.away_score:
            actual_h = 0.0
        else:
            actual_h = 0.5

        exp_h = expected_score(rh, ra, ha)

        weight = k * _tournament_weight(row.tournament) * _mov_multiplier(
            int(row.home_score) - int(row.away_score)
        )
        delta = weight * (actual_h - exp_h)
        ratings[h] = rh + delta
        ratings[a] = ra - delta

    return ratings


def team_rating(
    ratings: Mapping[str, float], team: str, *, init: float = ELO_INIT
) -> float:
    """Look up a team's rating, defaulting to ``init`` for unseen teams."""
    return ratings.get(team, init)


__all__ = [
    "compute_ratings",
    "expected_score",
    "rating_diff_to_win_prob",
    "team_rating",
]
