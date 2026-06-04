"""Tool: Elo lookup at a given as_of_date."""
from __future__ import annotations

import pandas as pd
from langchain_core.tools import tool

from worldcup.data.load import load_matches
from worldcup.features.elo import compute_ratings, team_rating


@tool("elo_tool", return_direct=False)
def elo_tool(team_a: str, team_b: str, as_of_date: str) -> dict:
    """Return Elo ratings (and the rating gap) for two teams as of an ISO date.

    Ratings are computed using only matches strictly before `as_of_date` — no leakage.
    """
    df = load_matches()
    ratings = compute_ratings(df, pd.Timestamp(as_of_date))
    r_a = team_rating(ratings, team_a)
    r_b = team_rating(ratings, team_b)
    return {
        "ok": True,
        "as_of": as_of_date,
        "team_a": team_a,
        "team_b": team_b,
        "rating_a": round(r_a, 1),
        "rating_b": round(r_b, 1),
        "rating_gap": round(r_a - r_b, 1),
    }
