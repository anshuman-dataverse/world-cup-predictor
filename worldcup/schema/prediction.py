"""Strict Pydantic schema for grounded predictions.

The structured-output enforcement is the grounding mechanism: the LLM cannot return
a valid response without supplying ``evidence`` and a non-empty ``limitations`` list.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class EvidenceRow(BaseModel):
    """One match-row citation. ``match_id`` indexes into the matches dataframe."""
    match_id: int = Field(..., description="Row id in the matches dataframe.")
    date: str = Field(..., description="ISO date of the cited match.")
    summary: str = Field(..., description="One-line factual summary of the match.")


class Scoreline(BaseModel):
    home_goals: int = Field(..., ge=0)
    away_goals: int = Field(..., ge=0)
    prob: float = Field(..., ge=0.0, le=1.0)


ConfidenceBand = Literal["low", "medium", "high"]


class PredictionSchema(BaseModel):
    """Final grounded prediction. The LLM populates pick + narrative; numbers come from math."""

    home: str
    away: str
    as_of: str = Field(..., description="ISO date the prediction was made for.")
    pick: Literal["home", "draw", "away"] = Field(
        ..., description="The model's single best call."
    )
    win_prob: float = Field(..., ge=0.0, le=1.0, description="P(home wins)")
    draw_prob: float = Field(..., ge=0.0, le=1.0, description="P(draw)")
    loss_prob: float = Field(..., ge=0.0, le=1.0, description="P(away wins)")
    likely_scorelines: list[Scoreline] = Field(
        ..., min_length=1, max_length=10,
        description="Top-k most likely final scorelines."
    )
    evidence: list[EvidenceRow] = Field(
        default_factory=list,
        description="Match rows actually used as evidence (with match_id citations).",
    )
    confidence_band: ConfidenceBand = Field(
        ..., description="Heuristic confidence band derived from spread between top probs."
    )
    limitations: list[str] = Field(
        ..., min_length=1,
        description=(
            "REQUIRED: list at least one limitation or assumption. The model is forced "
            "to acknowledge what it doesn't know."
        ),
    )
    rationale: str = Field(
        ..., min_length=20,
        description="Short prose narrative grounded in the cited evidence.",
    )

    @model_validator(mode="after")
    def probabilities_sum_to_one(self):
        total = self.win_prob + self.draw_prob + self.loss_prob
        if not (0.98 <= total <= 1.02):
            raise ValueError(
                f"win/draw/loss probabilities must sum to ~1.0 (got {total:.4f})"
            )
        return self


__all__ = ["PredictionSchema", "EvidenceRow", "Scoreline", "ConfidenceBand"]
