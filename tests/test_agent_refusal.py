"""Verify the grounded contracts the agent depends on:

1. The RAG retriever returns rows that can be cited by match_id.
2. The retriever returns NOTHING for queries about non-existent teams — which is
   what triggers the refusal path in the RAG prompt.
3. The synthesis tool ALWAYS produces a schema with non-empty limitations (even
   in the deterministic fallback used when no LLM key is configured).
4. The PredictionSchema enforces sum-to-one and non-empty limitations.
"""
from __future__ import annotations

import pytest

from worldcup.config import RESULTS_RAW_PATH
from worldcup.rag.indexer import build_index
from worldcup.rag.retriever import structured_lookup
from worldcup.data.load import load_matches
from worldcup.schema.prediction import PredictionSchema
from worldcup.tools import (
    elo_tool,
    form_tool,
    prediction_tool,
    retrieval_tool,
    synthesis_tool,
)


@pytest.fixture(scope="module", autouse=True)
def _ensure_index():
    if not RESULTS_RAW_PATH.exists():
        pytest.skip("Raw data missing — run scripts/download_data.py first.")
    build_index(rebuild=False)


def test_structured_lookup_returns_match_ids_for_real_pair():
    df = load_matches()
    rows = structured_lookup(df, teams=["Brazil", "Argentina"], limit=5)
    assert len(rows) > 0
    for r in rows:
        assert r.match_id >= 0
        assert "Brazil" in (r.home_team, r.away_team)
        assert "Argentina" in (r.home_team, r.away_team)


def test_retriever_empty_for_nonexistent_team():
    df = load_matches()
    rows = structured_lookup(df, teams=["Atlantis", "Wakanda"], limit=5)
    assert rows == [], "structured lookup should return empty for unknown teams"


def test_retrieval_tool_returns_evidence_rows_with_match_ids():
    out = retrieval_tool.invoke({
        "query": "Argentina vs France matches",
        "team_a": "Argentina",
        "team_b": "France",
    })
    assert out["ok"] is True
    assert out["n_rows"] > 0
    for r in out["rows"]:
        assert "match_id" in r
        assert isinstance(r["match_id"], int)


def test_synthesis_always_produces_valid_schema_with_limitations():
    out = synthesis_tool.invoke({
        "home": "Argentina",
        "away": "France",
        "as_of_date": "2022-12-18",
    })
    assert out["ok"] is True
    # Re-validate via the Pydantic schema to confirm the contract holds.
    p = PredictionSchema(**out["prediction"])
    assert len(p.limitations) >= 1
    assert p.rationale.strip()
    assert p.pick in {"home", "draw", "away"}
    assert abs(p.win_prob + p.draw_prob + p.loss_prob - 1.0) < 0.01


def test_elo_form_prediction_chain_consistent():
    elo = elo_tool.invoke({
        "team_a": "Argentina", "team_b": "France", "as_of_date": "2022-12-18",
    })
    form = form_tool.invoke({"team": "Argentina", "as_of_date": "2022-12-18"})
    pred = prediction_tool.invoke({
        "home": "Argentina", "away": "France", "as_of_date": "2022-12-18", "neutral": True,
    })["prediction"]
    # Higher Elo team should have a higher win prob than draw or loss prob.
    if elo["rating_a"] > elo["rating_b"]:
        assert pred["p_home"] >= pred["p_away"]
    # Form must have all required keys
    for k in ("matches", "wins", "draws", "losses", "goals_for", "goals_against"):
        assert k in form["form"]
