"""Probability calibration for the W/D/L predictor.

Approach
--------
A 3-class outcome (W/D/L) calibrator can be implemented in several ways. We use the
simplest robust thing that works: **per-class isotonic regression**, then renormalize.
Sample-efficient (~hundreds of matches), monotonic, no parametric assumption.

Falls back to Platt scaling (per-class sigmoid) if there's too little data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


@dataclass
class Calibrator:
    """Per-class probability calibrator. Fit on held-out historical predictions."""

    method: str = "isotonic"  # or "platt"
    iso_h: IsotonicRegression | None = None
    iso_d: IsotonicRegression | None = None
    iso_a: IsotonicRegression | None = None
    platt_h: LogisticRegression | None = None
    platt_d: LogisticRegression | None = None
    platt_a: LogisticRegression | None = None
    n_samples: int = 0
    notes: list[str] = field(default_factory=list)

    @staticmethod
    def fit(
        p_home: np.ndarray,
        p_draw: np.ndarray,
        p_away: np.ndarray,
        outcomes: np.ndarray,  # 0=home, 1=draw, 2=away
        *,
        min_samples_isotonic: int = 50,
    ) -> "Calibrator":
        n = len(outcomes)
        outcomes = np.asarray(outcomes)
        y_h = (outcomes == 0).astype(int)
        y_d = (outcomes == 1).astype(int)
        y_a = (outcomes == 2).astype(int)

        if n >= min_samples_isotonic:
            iso_h = IsotonicRegression(out_of_bounds="clip").fit(p_home, y_h)
            iso_d = IsotonicRegression(out_of_bounds="clip").fit(p_draw, y_d)
            iso_a = IsotonicRegression(out_of_bounds="clip").fit(p_away, y_a)
            return Calibrator(
                method="isotonic",
                iso_h=iso_h, iso_d=iso_d, iso_a=iso_a,
                n_samples=n,
            )

        platt_h = LogisticRegression().fit(p_home.reshape(-1, 1), y_h)
        platt_d = LogisticRegression().fit(p_draw.reshape(-1, 1), y_d)
        platt_a = LogisticRegression().fit(p_away.reshape(-1, 1), y_a)
        return Calibrator(
            method="platt",
            platt_h=platt_h, platt_d=platt_d, platt_a=platt_a,
            n_samples=n,
            notes=[f"Fell back to Platt scaling: only {n} samples (need {min_samples_isotonic} for isotonic)"],
        )

    def transform_wdl(self, p_h: float, p_d: float, p_a: float) -> tuple[float, float, float]:
        if self.method == "isotonic":
            ph = float(self.iso_h.predict(np.array([p_h]))[0])
            pd_ = float(self.iso_d.predict(np.array([p_d]))[0])
            pa = float(self.iso_a.predict(np.array([p_a]))[0])
        else:
            ph = float(self.platt_h.predict_proba(np.array([[p_h]]))[0, 1])
            pd_ = float(self.platt_d.predict_proba(np.array([[p_d]]))[0, 1])
            pa = float(self.platt_a.predict_proba(np.array([[p_a]]))[0, 1])
        total = ph + pd_ + pa
        if total <= 0:
            # Pathological — fall back to uncalibrated
            return p_h, p_d, p_a
        return ph / total, pd_ / total, pa / total


def reliability_data(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Return reliability-diagram data (binned mean prob vs observed frequency)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(probs, bins) - 1, 0, n_bins - 1)
    mean_pred = np.zeros(n_bins)
    obs_freq = np.zeros(n_bins)
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        mask = idx == b
        counts[b] = int(mask.sum())
        if mask.any():
            mean_pred[b] = float(probs[mask].mean())
            obs_freq[b] = float(labels[mask].mean())
    # Expected Calibration Error
    n = max(len(probs), 1)
    ece = float(np.sum(counts / n * np.abs(mean_pred - obs_freq)))
    return {
        "bin_edges": bins.tolist(),
        "mean_pred": mean_pred.tolist(),
        "obs_freq": obs_freq.tolist(),
        "counts": counts.tolist(),
        "ece": ece,
    }


__all__ = ["Calibrator", "reliability_data"]
