"""Hybrid retriever: vector search via Chroma + structured lookups via pandas.

For matches involving specific teams the structured path is exact and complete;
the vector path handles fuzzy/narrative queries. We combine both and return
unique rows with `match_id` citations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from worldcup.data.load import load_matches, world_cup_matches
from worldcup.rag.indexer import load_index


@dataclass
class RetrievedRow:
    match_id: int
    date: str
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    tournament: str
    summary: str

    def to_dict(self) -> dict:
        return {
            "match_id": self.match_id,
            "date": self.date,
            "summary": self.summary,
            "home_team": self.home_team,
            "away_team": self.away_team,
            "home_score": self.home_score,
            "away_score": self.away_score,
            "tournament": self.tournament,
        }


def _summarize_row(row) -> str:
    return (
        f"{row['date'].date().isoformat() if hasattr(row['date'],'date') else row['date']}: "
        f"{row['home_team']} {int(row['home_score'])}-{int(row['away_score'])} {row['away_team']} "
        f"({row['tournament']})"
    )


def structured_lookup(
    df: pd.DataFrame,
    *,
    teams: Iterable[str] | None = None,
    year: int | None = None,
    tournament_contains: str | None = None,
    limit: int = 20,
) -> list[RetrievedRow]:
    """Return matches matching the filters, newest first."""
    mask = pd.Series(True, index=df.index)
    if teams:
        teams = list(teams)
        if len(teams) == 1:
            mask &= (df["home_team"] == teams[0]) | (df["away_team"] == teams[0])
        else:
            pair = set(teams)
            mask &= df["home_team"].isin(pair) & df["away_team"].isin(pair)
    if year is not None:
        mask &= df["date"].dt.year == year
    if tournament_contains:
        mask &= df["tournament"].str.contains(tournament_contains, case=False, na=False)
    rows = df.loc[mask].sort_values("date", ascending=False).head(limit)
    return [
        RetrievedRow(
            match_id=int(r["match_id"]),
            date=r["date"].date().isoformat(),
            home_team=r["home_team"],
            away_team=r["away_team"],
            home_score=int(r["home_score"]),
            away_score=int(r["away_score"]),
            tournament=r["tournament"],
            summary=_summarize_row(r),
        )
        for _, r in rows.iterrows()
    ]


def vector_search(query: str, *, k: int = 8) -> list[RetrievedRow]:
    """Run Chroma similarity search. Returns rows as `RetrievedRow`s.

    Returns an empty list on any chromadb failure so callers can fall back to
    structured retrieval.
    """
    try:
        store = load_index()
        if store._collection.count() == 0:
            return []
        docs = store.similarity_search(query, k=k)
    except Exception:
        return []
    out = []
    for d in docs:
        m = d.metadata
        out.append(
            RetrievedRow(
                match_id=int(m["match_id"]),
                date=m["date"],
                home_team=m["home_team"],
                away_team=m["away_team"],
                home_score=int(m["home_score"]),
                away_score=int(m["away_score"]),
                tournament=m["tournament"],
                summary=d.page_content,
            )
        )
    return out


def hybrid_retrieve(
    query: str,
    *,
    teams: Iterable[str] | None = None,
    year: int | None = None,
    k_vector: int = 6,
    k_structured: int = 10,
) -> list[RetrievedRow]:
    """Combine structured + vector results, dedup by match_id.

    Only runs the structured lookup when at least one of (teams, year) is
    provided — otherwise the structured path just returns the latest N matches
    in the dataset, which floods the prompt with irrelevant rows.
    """
    df = load_matches()
    rows: dict[int, RetrievedRow] = {}
    if teams or year is not None:
        for r in structured_lookup(df, teams=teams, year=year, limit=k_structured):
            rows[r.match_id] = r
    for r in vector_search(query, k=k_vector):
        rows.setdefault(r.match_id, r)
    return list(rows.values())[: k_vector + k_structured]


def format_for_prompt(rows: list[RetrievedRow]) -> str:
    """Format rows as a numbered list with `match_id=...` citations."""
    if not rows:
        return "(no matching rows found)"
    return "\n".join(
        f"[match_id={r.match_id}] {r.summary}" for r in rows
    )


__all__ = [
    "RetrievedRow",
    "structured_lookup",
    "vector_search",
    "hybrid_retrieve",
    "format_for_prompt",
]
