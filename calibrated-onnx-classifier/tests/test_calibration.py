"""Unit tests for calibration metrics (ECE, Brier) and TemperatureScaler."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.calibration import (
    TemperatureScaler,
    compute_brier_score,
    compute_ece,
    softmax_numpy,
)


def test_ece_zero_on_perfect_calibration() -> None:
    """Perfectly confident and accurate predictions yield ECE == 0.0."""
    probs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    y_true = np.array([0, 1, 2, 3], dtype=np.int64)
    ece, bins = compute_ece(probs, y_true, n_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-12)
    assert sum(int(b["count"]) for b in bins) == len(y_true)


def test_ece_detects_overconfident_wrong_predictions() -> None:
    """Confident wrong predictions yield high ECE close to average confidence."""
    probs = np.array(
        [
            [0.95, 0.05, 0.0, 0.0],
            [0.90, 0.10, 0.0, 0.0],
            [0.0, 0.0, 0.92, 0.08],
        ],
        dtype=np.float64,
    )
    # Every top-1 prediction is wrong.
    y_true = np.array([1, 2, 0], dtype=np.int64)
    ece, _ = compute_ece(probs, y_true, n_bins=10)
    expected_avg_conf = (0.95 + 0.90 + 0.92) / 3.0
    assert ece == pytest.approx(expected_avg_conf, abs=1e-6)


def test_brier_score_exact_formula() -> None:
    """Verify multi-class Brier score against explicit hand calculation."""
    probs = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
        ],
        dtype=np.float64,
    )
    y_true = np.array([0, 2], dtype=np.int64)

    # Row 0: (0.7-1)^2 + (0.2-0)^2 + (0.1-0)^2 = 0.09 + 0.04 + 0.01 = 0.14
    # Row 1: (0.1-0)^2 + (0.8-0)^2 + (0.1-1)^2 = 0.01 + 0.64 + 0.81 = 1.46
    expected = (0.14 + 1.46) / 2.0
    assert compute_brier_score(probs, y_true) == pytest.approx(expected, abs=1e-12)


def test_temperature_scaling_preserves_argmax_ordering() -> None:
    """Scaling logits by any positive T > 0 never changes top-1 or rank ordering."""
    rng = np.random.default_rng(123)
    logits = rng.normal(loc=0.0, scale=4.0, size=(200, 4)).astype(np.float32)
    base_argmax = np.argmax(logits, axis=1)
    base_ranking = np.argsort(logits, axis=1)

    for temp in (0.25, 0.7, 1.0, 1.85, 5.0):
        scaler = TemperatureScaler(init_temperature=temp)
        with torch.no_grad():
            scaled_logits = scaler(torch.from_numpy(logits)).numpy()
        scaled_probs = softmax_numpy(logits, temperature=temp)

        assert np.array_equal(np.argmax(scaled_logits, axis=1), base_argmax)
        assert np.array_equal(np.argmax(scaled_probs, axis=1), base_argmax)
        assert np.array_equal(np.argsort(scaled_logits, axis=1), base_ranking)


def test_temperature_scaler_reduces_overconfident_nll_and_ece() -> None:
    """Fitting TemperatureScaler on overconfident logits raises T and lowers NLL/ECE."""
    rng = np.random.default_rng(7)
    n_samples = 400
    raw_logits = rng.normal(loc=0.0, scale=1.0, size=(n_samples, 4))
    y_cal = np.argmax(raw_logits, axis=1).copy()

    # Flip 20% of labels and amplify logits to simulate severe overconfidence.
    flip_mask = rng.random(n_samples) < 0.20
    y_cal[flip_mask] = (y_cal[flip_mask] + 1) % 4
    overconfident_logits = (raw_logits * 6.0).astype(np.float32)

    scaler = TemperatureScaler(init_temperature=1.0)
    stats = scaler.fit(overconfident_logits, y_cal)

    assert stats["temperature"] > 1.2
    assert stats["nll_after"] < stats["nll_before"]
    assert stats["ece_after"] < stats["ece_before"]
    # Argmax on the logits must remain untouched.
    with torch.no_grad():
        scaled_logits = scaler(torch.from_numpy(overconfident_logits)).numpy()
    assert np.array_equal(
        np.argmax(overconfident_logits, axis=1),
        np.argmax(scaled_logits, axis=1),
    )
