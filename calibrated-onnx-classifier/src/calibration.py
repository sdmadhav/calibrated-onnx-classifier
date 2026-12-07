"""Probability calibration metrics (ECE, Brier) and PyTorch Temperature Scaling."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn


def softmax_numpy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable NumPy softmax with optional temperature scaling."""
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be strictly positive, got {temperature}.")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
    return probs.astype(np.float64)


def compute_ece(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, list[dict[str, float | int]]]:
    """Compute Expected Calibration Error (ECE) and reliability bin statistics in NumPy.

    Args:
        probs: Predicted class probabilities of shape (N, C).
        y_true: Ground-truth integer labels of shape (N,).
        n_bins: Number of equal-width confidence bins in [0, 1].

    Returns:
        Tuple of (ece_score, list_of_bin_dicts).
    """
    if n_bins <= 0:
        raise ValueError("n_bins must be a positive integer.")

    probs_arr = np.asarray(probs, dtype=np.float64)
    labels_arr = np.asarray(y_true, dtype=np.int64)
    if probs_arr.ndim != 2:
        raise ValueError("probs must be a 2D array of shape (N, C).")
    if len(probs_arr) != len(labels_arr):
        raise ValueError("probs and y_true must have identical sample counts.")
    if len(probs_arr) == 0:
        return 0.0, []

    confidences = np.max(probs_arr, axis=1)
    predictions = np.argmax(probs_arr, axis=1)
    accuracies = (predictions == labels_arr).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_summary: list[dict[str, float | int]] = []
    n_samples = float(len(labels_arr))

    for idx in range(n_bins):
        bin_lower = float(bin_boundaries[idx])
        bin_upper = float(bin_boundaries[idx + 1])

        if idx == 0:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)

        count = int(np.sum(in_bin))
        if count > 0:
            bin_acc = float(np.mean(accuracies[in_bin]))
            bin_conf = float(np.mean(confidences[in_bin]))
            gap = abs(bin_acc - bin_conf)
            ece += (count / n_samples) * gap
        else:
            bin_acc = 0.0
            bin_conf = 0.0
            gap = 0.0

        bins_summary.append(
            {
                "bin_index": idx,
                "bin_lower": bin_lower,
                "bin_upper": bin_upper,
                "count": count,
                "avg_confidence": bin_conf,
                "accuracy": bin_acc,
                "gap": gap,
            }
        )

    return float(ece), bins_summary


def compute_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute multi-class Brier score from scratch in NumPy.

    Definition: mean_i sum_c (p_{i,c} - y_{i,c})^2.
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    labels_arr = np.asarray(y_true, dtype=np.int64)
    if probs_arr.ndim != 2:
        raise ValueError("probs must be a 2D array of shape (N, C).")
    if len(probs_arr) != len(labels_arr):
        raise ValueError("probs and y_true must have identical sample counts.")
    if len(probs_arr) == 0:
        return 0.0

    num_classes = probs_arr.shape[1]
    one_hot = np.zeros_like(probs_arr, dtype=np.float64)
    one_hot[np.arange(len(labels_arr)), labels_arr] = 1.0
    return float(np.mean(np.sum((probs_arr - one_hot) ** 2, axis=1)))


class TemperatureScaler(nn.Module):
    """Post-hoc Temperature Scaling module that preserves top-1 argmax predictions.

    Parameterizes temperature in log-space (T = exp(log_temperature)) so T > 0
    is strictly guaranteed during optimization and inference.
    """

    def __init__(
        self,
        base_model: nn.Module | None = None,
        init_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if init_temperature <= 0.0:
            raise ValueError("init_temperature must be strictly positive.")
        self.base_model = base_model
        self.log_temperature = nn.Parameter(
            torch.tensor([np.log(init_temperature)], dtype=torch.float32)
        )

    @property
    def temperature(self) -> float:
        """Current scalar temperature value."""
        return float(torch.exp(self.log_temperature).detach().cpu().item())

    def set_temperature(self, value: float) -> None:
        """Manually set temperature scalar (must be > 0)."""
        if value <= 0.0:
            raise ValueError("Temperature must be strictly positive.")
        with torch.no_grad():
            self.log_temperature.fill_(float(np.log(value)))

    def scale_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Divide logits by positive temperature scalar."""
        temp = torch.exp(self.log_temperature).clamp(min=1e-4, max=100.0)
        return logits / temp

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Scale raw logits directly, or run base_model then scale its output logits."""
        logits = self.base_model(inputs) if self.base_model is not None else inputs
        return self.scale_logits(logits)

    def fit(
        self,
        logits_cal: np.ndarray | torch.Tensor,
        y_cal: np.ndarray | torch.Tensor,
        lr: float = 0.05,
        max_iter: int = 100,
    ) -> dict[str, Any]:
        """Optimize temperature scalar on held-out calibration logits using NLL."""
        logits_tensor = torch.as_tensor(logits_cal, dtype=torch.float32)
        labels_tensor = torch.as_tensor(y_cal, dtype=torch.long)

        criterion = nn.CrossEntropyLoss()
        with torch.no_grad():
            nll_before = float(criterion(logits_tensor, labels_tensor).item())
            probs_before = softmax_numpy(logits_tensor.numpy(), temperature=1.0)
            ece_before, _ = compute_ece(probs_before, labels_tensor.numpy())

        optimizer = torch.optim.LBFGS(
            [self.log_temperature],
            lr=lr,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
        )

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            scaled = self.scale_logits(logits_tensor)
            loss = criterion(scaled, labels_tensor)
            loss.backward()
            return loss

        optimizer.step(_closure)

        with torch.no_grad():
            scaled_after = self.scale_logits(logits_tensor)
            nll_after = float(criterion(scaled_after, labels_tensor).item())
            probs_after = softmax_numpy(
                logits_tensor.numpy(), temperature=self.temperature
            )
            ece_after, _ = compute_ece(probs_after, labels_tensor.numpy())

        return {
            "temperature": self.temperature,
            "nll_before": nll_before,
            "nll_after": nll_after,
            "ece_before": ece_before,
            "ece_after": ece_after,
        }
