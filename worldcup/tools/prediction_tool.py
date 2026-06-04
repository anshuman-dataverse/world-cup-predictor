"""Tool: full deterministic W/D/L + scoreline prediction."""
from __future__ import annotations

import pandas as pd
from langchain_core.tools import tool

from worldcup.data.load import load_matches
from worldcup.model.predictor import predict_match


@tool("prediction_tool", return_direct=False)
def prediction_tool(
    home: str,
    away: str,
    as_of_date: str,
    neutral: bool = True,
) -> dict:
    """Return W/D/L probabilities + top scorelines for a matchup.

    The numbers come from the deterministic Elo + Dixon-Coles pipeline. NEVER
    invent or modify these probabilities — pass them through unchanged.
    """
    df = load_matches()
    p = predict_match(df, home, away, pd.Timestamp(as_of_date), neutral=neutral)
    return {"ok": True, "prediction": p.to_dict()}
