"""PredictionSchema enforcement — the grounding contract."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from worldcup.schema.prediction import PredictionSchema, Scoreline


def _valid_payload(**overrides):
    base = dict(
        home="Argentina",
        away="France",
        as_of="2022-12-18",
        pick="home",
        win_prob=0.45,
        draw_prob=0.30,
        loss_prob=0.25,
        likely_scorelines=[Scoreline(home_goals=1, away_goals=1, prob=0.14)],
        evidence=[],
        confidence_band="medium",
        limitations=["No injury data; model uses results only."],
        rationale=(
            "Argentina entered the final with the higher Elo and recent attacking form. "
            "Even so, the gap is modest, so a draw or France win is plausible."
        ),
    )
    base.update(overrides)
    return base


def test_valid_payload_accepts():
    p = PredictionSchema(**_valid_payload())
    assert p.pick == "home"


def test_limitations_required_nonempty():
    with pytest.raises(ValidationError):
        PredictionSchema(**_valid_payload(limitations=[]))


def test_probabilities_must_sum_to_one():
    with pytest.raises(ValidationError):
        PredictionSchema(**_valid_payload(win_prob=0.5, draw_prob=0.5, loss_prob=0.5))


def test_negative_goals_rejected():
    with pytest.raises(ValidationError):
        Scoreline(home_goals=-1, away_goals=0, prob=0.1)


def test_pick_must_be_enum():
    with pytest.raises(ValidationError):
        PredictionSchema(**_valid_payload(pick="winner"))


def test_rationale_too_short_rejected():
    with pytest.raises(ValidationError):
        PredictionSchema(**_valid_payload(rationale="too short"))
