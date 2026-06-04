"""Tool: LLM-driven synthesis of a structured PredictionSchema.

This is the only tool that calls the LLM. If no API key is configured, it falls
back to a deterministic synthesis that fills in the schema from the numbers and
evidence without prose flair — so downstream code never breaks.
"""
from __future__ import annotations

import pandas as pd
from langchain_core.tools import tool

from worldcup.agent.llm_factory import has_any_llm_key, make_llm
from worldcup.agent.profile import load_profile
from worldcup.agent.prompts import SYNTHESIS
from worldcup.data.load import load_matches
from worldcup.features.h2h import h2h_rows
from worldcup.model.predictor import predict_match
from worldcup.schema.prediction import (
    EvidenceRow,
    PredictionSchema,
    Scoreline,
)


def _confidence_band(p_h: float, p_d: float, p_a: float) -> str:
    spread = max(p_h, p_d, p_a) - min(p_h, p_d, p_a)
    if spread < 0.10:
        return "low"
    if spread < 0.25:
        return "medium"
    return "high"


def _pick(p_h: float, p_d: float, p_a: float) -> str:
    return ["home", "draw", "away"][int(__import__("numpy").argmax([p_h, p_d, p_a]))]


def _build_evidence(df, home: str, away: str, as_of_date) -> list[EvidenceRow]:
    rows = h2h_rows(df, home, away, pd.Timestamp(as_of_date), limit=3)
    out = []
    for _, r in rows.iterrows():
        out.append(
            EvidenceRow(
                match_id=int(r["match_id"]),
                date=r["date"].date().isoformat(),
                summary=(
                    f"{r['home_team']} {int(r['home_score'])}-{int(r['away_score'])} "
                    f"{r['away_team']} ({r['tournament']})"
                ),
            )
        )
    return out


def _deterministic_synthesis(
    pred_dict: dict, evidence: list[EvidenceRow], home: str, away: str, as_of_date: str
) -> PredictionSchema:
    p_h, p_d, p_a = pred_dict["p_home"], pred_dict["p_draw"], pred_dict["p_away"]
    pick = _pick(p_h, p_d, p_a)
    scorelines = [
        Scoreline(home_goals=s["home_goals"], away_goals=s["away_goals"], prob=s["prob"])
        for s in pred_dict["top_scorelines"][:5]
    ]
    gap = pred_dict["rating_home"] - pred_dict["rating_away"]
    rationale = (
        f"Elo gives {home} a rating of {pred_dict['rating_home']} versus "
        f"{pred_dict['rating_away']} for {away} (gap {gap:+.0f}). Expected goals are "
        f"{pred_dict['lam_home']} for {home} and {pred_dict['lam_away']} for {away}; "
        f"the Dixon-Coles scoreline grid favors {pick} with a probability spread of "
        f"{max(p_h, p_d, p_a) - min(p_h, p_d, p_a):.2f}."
    )
    limitations = [
        "No injury, suspension, weather, or tactical data is modeled.",
        "Ratings are computed from results only; the model does not see lineup changes.",
        "Recent form is a 10-match window — short-term variance can mislead.",
    ]
    return PredictionSchema(
        home=home,
        away=away,
        as_of=as_of_date,
        pick=pick,
        win_prob=p_h,
        draw_prob=p_d,
        loss_prob=p_a,
        likely_scorelines=scorelines,
        evidence=evidence,
        confidence_band=_confidence_band(p_h, p_d, p_a),
        limitations=limitations,
        rationale=rationale,
    )


@tool("synthesis_tool", return_direct=False)
def synthesis_tool(
    home: str,
    away: str,
    as_of_date: str,
    neutral: bool = True,
) -> dict:
    """Produce a grounded PredictionSchema: numbers from the math layer, narrative
    + limitations from the LLM (or deterministic fallback when no key is set).
    """
    df = load_matches()
    pred = predict_match(df, home, away, pd.Timestamp(as_of_date), neutral=neutral).to_dict()
    evidence = _build_evidence(df, home, away, as_of_date)

    if not has_any_llm_key():
        schema = _deterministic_synthesis(pred, evidence, home, away, as_of_date)
        return {"ok": True, "prediction": schema.model_dump(), "fallback": True}

    profile = load_profile()
    llm = make_llm(temperature=0)
    structured = llm.with_structured_output(PredictionSchema)
    chain = SYNTHESIS | structured
    result: PredictionSchema = chain.invoke({
        "home": home,
        "away": away,
        "as_of": as_of_date,
        "neutral": neutral,
        "numbers": pred,
        "evidence": [e.model_dump() for e in evidence],
        "profile_summary": profile.describe(),
    })
    # Enforce: pick must align with the math (the LLM is not allowed to change probs).
    result.win_prob = pred["p_home"]
    result.draw_prob = pred["p_draw"]
    result.loss_prob = pred["p_away"]
    return {"ok": True, "prediction": result.model_dump(), "fallback": False}
