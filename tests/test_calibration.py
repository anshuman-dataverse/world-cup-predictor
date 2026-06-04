"""Sanity checks for calibration + backtest pipeline (with mini data, fast)."""
from __future__ import annotations

import numpy as np
import pytest

from worldcup.eval.metrics import (
    accuracy_top1,
    expected_calibration_error,
    log_loss,
    multiclass_brier,
)
from worldcup.model.calibration import Calibrator, reliability_data


def test_brier_bounds():
    probs = np.array([[1.0, 0.0, 0.0]])
    outs = np.array([0])
    assert multiclass_brier(probs, outs) == 0.0  # perfect


def test_brier_random_is_two_thirds():
    rng = np.random.default_rng(0)
    n = 5000
    probs = np.full((n, 3), 1 / 3)
    outs = rng.integers(0, 3, size=n)
    assert abs(multiclass_brier(probs, outs) - 2 / 3) < 0.02


def test_calibrator_isotonic_fit_and_transform():
    rng = np.random.default_rng(42)
    n = 300
    # Build a deliberately miscalibrated stream: predictions twice the true rate
    p_h_raw = rng.beta(2, 5, size=n) * 0.5  # underconfident on home
    p_d = rng.beta(1, 3, size=n) * 0.3
    p_a = 1 - p_h_raw - p_d
    # True outcomes: home with prob ~p_h_raw, etc.
    outs = np.zeros(n, dtype=int)
    for i in range(n):
        r = rng.random()
        if r < p_h_raw[i] * 2:  # double the home rate intentionally
            outs[i] = 0
        elif r < p_h_raw[i] * 2 + p_d[i]:
            outs[i] = 1
        else:
            outs[i] = 2
    cal = Calibrator.fit(p_h_raw, p_d, p_a, outs)
    assert cal.method == "isotonic"
    ph, pd_, pa = cal.transform_wdl(0.2, 0.25, 0.55)
    assert abs(ph + pd_ + pa - 1.0) < 1e-6


def test_calibrator_falls_back_to_platt_on_small_n():
    rng = np.random.default_rng(0)
    n = 20
    probs = rng.dirichlet([1, 1, 1], size=n)
    outs = rng.integers(0, 3, size=n)
    cal = Calibrator.fit(probs[:, 0], probs[:, 1], probs[:, 2], outs)
    assert cal.method == "platt"


def test_reliability_returns_well_formed_data():
    rng = np.random.default_rng(0)
    probs = rng.random(1000)
    labels = (rng.random(1000) < probs).astype(int)
    r = reliability_data(probs, labels, n_bins=10)
    assert len(r["mean_pred"]) == 10
    assert len(r["obs_freq"]) == 10
    assert 0.0 <= r["ece"] <= 1.0


def test_log_loss_penalizes_overconfidence():
    confident_wrong = np.array([[0.99, 0.005, 0.005]])
    confident_right = np.array([[0.99, 0.005, 0.005]])
    assert log_loss(confident_wrong, np.array([2])) > log_loss(confident_right, np.array([0]))


def test_accuracy_picks_argmax():
    probs = np.array([[0.1, 0.2, 0.7], [0.5, 0.3, 0.2]])
    outs = np.array([2, 0])
    assert accuracy_top1(probs, outs) == 1.0
