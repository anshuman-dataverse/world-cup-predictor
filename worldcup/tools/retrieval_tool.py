"""Tool: hybrid retrieval over match history (structured + vector)."""
from __future__ import annotations

from langchain_core.tools import tool

from worldcup.rag.retriever import format_for_prompt, hybrid_retrieve


@tool("retrieval_tool", return_direct=False)
def retrieval_tool(
    query: str,
    team_a: str | None = None,
    team_b: str | None = None,
    year: int | None = None,
    k: int = 10,
) -> dict:
    """Retrieve match rows relevant to a question.

    Combines exact structured lookup (when team_a/team_b/year are supplied) with
    Chroma vector search. Returns rows with `match_id` so they can be cited.
    """
    teams = [t for t in (team_a, team_b) if t]
    rows = hybrid_retrieve(query, teams=teams or None, year=year, k_vector=k, k_structured=k)
    return {
        "ok": True,
        "n_rows": len(rows),
        "rows": [r.to_dict() for r in rows],
        "formatted": format_for_prompt(rows),
    }
