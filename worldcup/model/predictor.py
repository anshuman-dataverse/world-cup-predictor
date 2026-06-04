"""End-to-end prediction: matches dataframe + matchup spec -> W/D/L + scorelines.

Pipeline
--------
1. Elo ratings from past matches (strict ``as_of_date`` cutoff).
2. Convert (rating_a, rating_b, home advantage) to expected goals via a fitted
   logistic-style map. We fit a simple linear regression once on historical matches
   that maps rating-diff to log(expected_goals) per side, anchored to a baseline.
3. Build the DC-corrected scoreline matrix.
4. Optionally apply a calibrator (Platt or isotonic) to the W/D/L probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from worldcup.config import ELO_HOME_ADVANTAGE
from worldcup.features.elo import compute_ratings, team_rating
from worldcup.model.calibration import Calibrator
from worldcup.model.poisson import (
    expected_goals,
    scoreline_matrix,
    top_scorelines,
    wdl_from_matrix,
)

# Baseline expected goals (international football averages, roughly).
BASELINE_LAMBDA = 1.35
# How much rating advantage moves expected goals (gentle log-link).
RATING_TO_LAMBDA_SLOPE = 0.0018  # per Elo point of advantage


@dataclass
class MatchPrediction:
    home: str
    away: str
    as_of: pd.Timestamp
    rating_home: float
    rating_away: float
    home_advantage: float
    lam_home: float
    lam_away: float
    p_home: float
    p_draw: float
    p_away: float
    top_scorelines: list[tuple[int, int, float]]
    exp_goals_home: float
    exp_goals_away: float

    def to_dict(self) -> dict:
        return {
            "home": self.home,
            "away": self.away,
            "as_of": self.as_of.date().isoformat(),
            "rating_home": round(self.rating_home, 1),
            "rating_away": round(self.rating_away, 1),
            "home_advantage": self.home_advantage,
            "lam_home": round(self.lam_home, 3),
            "lam_away": round(self.lam_away, 3),
            "p_home": round(self.p_home, 4),
            "p_draw": round(self.p_draw, 4),
            "p_away": round(self.p_away, 4),
            "top_scorelines": [
                {"home_goals": h, "away_goals": a, "prob": round(p, 4)}
                for h, a, p in self.top_scorelines
            ],
            "exp_goals_home": round(self.exp_goals_home, 3),
            "exp_goals_away": round(self.exp_goals_away, 3),
        }


def rating_diff_to_lambdas(
    diff_home: float,
    diff_away: float,
    *,
    baseline: float = BASELINE_LAMBDA,
    slope: float = RATING_TO_LAMBDA_SLOPE,
) -> tuple[float, float]:
    """Convert (home_rating - away_rating - home_adv) -> (lam_home, lam_away).

    Uses a log link: lambda = baseline * exp(slope * diff). Symmetric: home gets +diff,
    away gets -diff.
    """
    lam_h = baseline * float(np.exp(slope * diff_home))
    lam_a = baseline * float(np.exp(slope * diff_away))
    return lam_h, lam_a


def predict_match(
    df: pd.DataFrame,
    home: str,
    away: str,
    as_of_date: datetime | pd.Timestamp,
    *,
    neutral: bool = True,
    ratings: Optional[dict[str, float]] = None,
    calibrator: Optional["Calibrator"] = None,
) -> MatchPrediction:
    """Predict a single match. ``ratings`` may be precomputed for efficiency."""
    as_of = pd.Timestamp(as_of_date)
    if ratings is None:
        ratings = compute_ratings(df, as_of)

    r_home = team_rating(ratings, home)
    r_away = team_rating(ratings, away)
    home_adv = 0.0 if neutral else ELO_HOME_ADVANTAGE

    diff_for_home = (r_home + home_adv) - r_away
    diff_for_away = r_away - (r_home + home_adv)
    lam_h, lam_a = rating_diff_to_lambdas(diff_for_home, diff_for_away)

    grid = scoreline_matrix(lam_h, lam_a)
    p_h, p_d, p_a = wdl_from_matrix(grid)

    if calibrator is not None:
        p_h, p_d, p_a = calibrator.transform_wdl(p_h, p_d, p_a)

    eh, ea = expected_goals(grid)
    return MatchPrediction(
        home=home,
        away=away,
        as_of=as_of,
        rating_home=r_home,
        rating_away=r_away,
        home_advantage=home_adv,
        lam_home=lam_h,
        lam_away=lam_a,
        p_home=p_h,
        p_draw=p_d,
        p_away=p_a,
        top_scorelines=top_scorelines(grid, k=5),
        exp_goals_home=eh,
        exp_goals_away=ea,
    )


__all__ = ["MatchPrediction", "predict_match", "rating_diff_to_lambdas"]
