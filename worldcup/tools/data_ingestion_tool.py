"""Tool: load + validate the matches dataframe."""
from __future__ import annotations

from langchain_core.tools import tool

from worldcup.data.load import load_matches
from worldcup.data.validate import validate_results


@tool("data_ingestion_tool", return_direct=False)
def data_ingestion_tool() -> dict:
    """Load the cached matches dataframe and report its validation summary."""
    df = load_matches()
    report = validate_results(df)
    return {
        "ok": True,
        "rows": report.rows,
        "date_range": [report.date_min.date().isoformat(), report.date_max.date().isoformat()],
        "unique_tournaments": report.unique_tournaments,
        "world_cup_rows": report.world_cup_rows,
        "warnings": report.warnings,
    }
