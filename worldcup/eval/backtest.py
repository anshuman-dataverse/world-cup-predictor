"""Walk-forward backtest over a set of World Cups.

For each match M:
- Compute Elo ratings using ONLY matches with date < M.date
- Build a prediction (and run each baseline)
- Score the prediction against the actual outcome

Then aggregate metrics per model.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from tqdm import tqdm

from worldcup.config import BACKTEST_WORLD_CUPS
from worldcup.data.load import load_matches, matches_in_year
from worldcup.eval.baselines import BASELINES
from worldcup.eval.metrics import (
    accuracy_top1,
    expected_calibration_error,
    log_loss,
    multiclass_brier,
    outcome_from_scores,
)
from worldcup.features.elo import compute_ratings
from worldcup.model.predictor import predict_match


@dataclass
class BacktestRow:
    date: str
    year: int
    home: str
    away: str
    outcome: int
    probs_by_model: dict[str, tuple[float, float, float]]


@dataclass
class ModelScore:
    name: str
    brier: float
    accuracy: float
    log_loss: float
    ece: float
    n: int

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "brier": round(self.brier, 4),
            "accuracy": round(self.accuracy, 4),
            "log_loss": round(self.log_loss, 4),
            "ece": round(self.ece, 4),
            "n": self.n,
        }


@dataclass
class BacktestResult:
    rows: list[BacktestRow]
    scores: dict[str, ModelScore]
    years: list[int]
    paul_simulation: dict = field(default_factory=dict)

    def leaderboard(self) -> pd.DataFrame:
        rows = [s.to_dict() for s in self.scores.values()]
        return pd.DataFrame(rows).sort_values("brier").reset_index(drop=True)

    def model_probs_outcomes(self, model: str) -> tuple[np.ndarray, np.ndarray]:
        probs = np.array([r.probs_by_model[model] for r in self.rows])
        outs = np.array([r.outcome for r in self.rows], dtype=int)
        return probs, outs


def run_backtest(
    df: pd.DataFrame | None = None,
    *,
    years: Sequence[int] = BACKTEST_WORLD_CUPS,
    use_calibrator: bool = False,
    verbose: bool = True,
) -> BacktestResult:
    """Walk through each match in each year and score every model."""
    if df is None:
        df = load_matches()

    target_rows = []
    for y in years:
        target_rows.append(matches_in_year(df, y))
    target = pd.concat(target_rows, ignore_index=True).sort_values("date")

    rows: list[BacktestRow] = []
    iterator = target.itertuples(index=False)
    if verbose:
        iterator = tqdm(list(target.itertuples(index=False)), desc="backtest")

    last_as_of = None
    cached_ratings: dict[str, float] | None = None

    for m in iterator:
        as_of = pd.Timestamp(m.date)
        # Cache Elo if the cutoff hasn't moved (multiple matches same day).
        if as_of != last_as_of:
            cached_ratings = compute_ratings(df, as_of)
            last_as_of = as_of

        # Our model:
        ours = predict_match(df, m.home_team, m.away_team, as_of, neutral=True, ratings=cached_ratings)
        probs_by_model: dict[str, tuple[float, float, float]] = {
            "model_dc_elo": (ours.p_home, ours.p_draw, ours.p_away)
        }
        for name, fn in BASELINES.items():
            probs_by_model[name] = fn(df, m.home_team, m.away_team, as_of)

        rows.append(
            BacktestRow(
                date=as_of.date().isoformat(),
                year=as_of.year,
                home=m.home_team,
                away=m.away_team,
                outcome=outcome_from_scores(int(m.home_score), int(m.away_score)),
                probs_by_model=probs_by_model,
            )
        )

    # Score every model.
    scores: dict[str, ModelScore] = {}
    outs = np.array([r.outcome for r in rows], dtype=int)
    model_names = list(rows[0].probs_by_model.keys())
    for name in model_names:
        probs = np.array([r.probs_by_model[name] for r in rows])
        scores[name] = ModelScore(
            name=name,
            brier=multiclass_brier(probs, outs),
            accuracy=accuracy_top1(probs, outs),
            log_loss=log_loss(probs, outs),
            ece=expected_calibration_error(probs, outs),
            n=len(rows),
        )

    paul_sim = simulate_paul(rows, n_trials=10_000, seed=42)
    return BacktestResult(rows=rows, scores=scores, years=list(years), paul_simulation=paul_sim)


def simulate_paul(rows: list[BacktestRow], *, n_trials: int = 10_000, seed: int = 42) -> dict:
    """Paul made 8 coin-flip picks. Simulate what fraction of times a coin-flipper
    matches his 8/8 streak, and compare to our model's accuracy on the same matches.

    To make the comparison clean, sample 8 random matches from the backtest pool
    per trial and ask: does our model get all 8 right?
    """
    rng = np.random.default_rng(seed)
    n = len(rows)
    if n < 8:
        return {"note": "not enough rows to simulate"}

    paul_perfect = 0
    model_perfect = 0
    for _ in range(n_trials):
        idx = rng.choice(n, size=8, replace=False)
        picks = rows
        # Paul: coin flip (ignore draws → he just gets unlucky on draws)
        coin = rng.integers(0, 2, size=8)  # 0=home, 1=away (Paul never picked draw)
        outs = np.array([picks[i].outcome for i in idx])
        # Coin-flipper is correct only when outcome matches the binary guess AND outcome != draw
        paul_correct = sum(
            int(coin[k] == 0 and outs[k] == 0 or coin[k] == 1 and outs[k] == 2)
            for k in range(8)
        )
        if paul_correct == 8:
            paul_perfect += 1
        # Our model: top-1 pick
        model_picks = [int(np.argmax(picks[i].probs_by_model["model_dc_elo"])) for i in idx]
        if all(model_picks[k] == outs[k] for k in range(8)):
            model_perfect += 1

    return {
        "trials": n_trials,
        "paul_8_of_8_rate": paul_perfect / n_trials,
        "model_8_of_8_rate": model_perfect / n_trials,
        "paul_expected_correct": 0.5 ** 8 * n_trials / n_trials * 8,  # 4
        "interpretation": (
            f"In {n_trials} random samples of 8 matches: a Paul-style coin flipper "
            f"got all 8 right {paul_perfect} times ({paul_perfect / n_trials:.4%}); "
            f"our model got all 8 right {model_perfect} times ({model_perfect / n_trials:.4%})."
        ),
    }


__all__ = ["run_backtest", "BacktestResult", "ModelScore", "BacktestRow"]
