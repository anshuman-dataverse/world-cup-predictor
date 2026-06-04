"""Probabilistic-classification metrics for 3-way (W/D/L) outcomes."""
from __future__ import annotations

import numpy as np


def multiclass_brier(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Brier score over one-hot outcomes. Lower is better. Random ~ 0.667."""
    probs = np.asarray(probs)
    outcomes = np.asarray(outcomes)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(outcomes)), outcomes] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def accuracy_top1(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Pick the most-likely class; fraction correct."""
    pred = np.asarray(probs).argmax(axis=1)
    return float(np.mean(pred == np.asarray(outcomes)))


def log_loss(probs: np.ndarray, outcomes: np.ndarray, *, eps: float = 1e-12) -> float:
    """Cross-entropy. Lower is better. Uniform (1/3) gives ~1.099."""
    probs = np.clip(np.asarray(probs), eps, 1.0)
    chosen = probs[np.arange(len(outcomes)), np.asarray(outcomes)]
    return float(-np.mean(np.log(chosen)))


def expected_calibration_error(
    probs: np.ndarray, outcomes: np.ndarray, *, n_bins: int = 10
) -> float:
    """ECE on the predicted-class confidence (Naeini et al. 2015)."""
    probs = np.asarray(probs)
    outcomes = np.asarray(outcomes)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == outcomes).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += (mask.sum() / n) * abs(conf[mask].mean() - correct[mask].mean())
    return float(ece)


def outcome_from_scores(home: int, away: int) -> int:
    """0=home win, 1=draw, 2=away win."""
    if home > away:
        return 0
    if home < away:
        return 2
    return 1


__all__ = [
    "multiclass_brier",
    "accuracy_top1",
    "log_loss",
    "expected_calibration_error",
    "outcome_from_scores",
]
