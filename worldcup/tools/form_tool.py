"""Tool: recent form summary for a team."""
from __future__ import annotations

import pandas as pd
from langchain_core.tools import tool

from worldcup.data.load import load_matches
from worldcup.features.form import team_form
from worldcup.features.h2h import h2h_summary


@tool("form_tool", return_direct=False)
def form_tool(team: str, as_of_date: str, last_n: int = 10, opponent: str | None = None) -> dict:
    """Return recent form for `team` as of `as_of_date` (ISO date).

    Optionally also includes head-to-head record against `opponent`.
    """
    df = load_matches()
    as_of = pd.Timestamp(as_of_date)
    form = team_form(df, team, as_of, last_n=last_n).to_dict()
    out: dict = {"form": form}
    if opponent:
        out["h2h"] = h2h_summary(df, team, opponent, as_of).to_dict()
    return {"ok": True, **out}
