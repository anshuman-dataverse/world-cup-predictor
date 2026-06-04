"""Tool: backtest leaderboard + Paul simulation."""
from __future__ import annotations

from langchain_core.tools import tool

from worldcup.config import BACKTEST_WORLD_CUPS
from worldcup.eval.backtest import run_backtest


@tool("evaluation_tool", return_direct=False)
def evaluation_tool(years: list[int] | None = None) -> dict:
    """Run the walk-forward backtest and return the leaderboard + Paul comparison.

    `years` defaults to (2010, 2014, 2018, 2022).
    """
    yrs = tuple(years) if years else BACKTEST_WORLD_CUPS
    result = run_backtest(years=yrs, verbose=False)
    return {
        "ok": True,
        "years": list(yrs),
        "leaderboard": result.leaderboard().to_dict(orient="records"),
        "paul_simulation": result.paul_simulation,
        "n_matches": len(result.rows),
    }
