"""PyTorch MLP classifier, training loop, and evaluation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence
import random

import numpy as np
from scipy.sparse import issparse
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from src.calibration import softmax_numpy


class SparseFeatureDataset(Dataset):
    """Memory-friendly PyTorch Dataset wrapping sparse or dense TF-IDF matrices."""

    def __init__(self, X: np.ndarray | object, y: np.ndarray) -> None:
        self.X = X
        self.y = torch.as_tensor(y, dtype=torch.long)
        self._is_sparse = issparse(X)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.X[idx].toarray().squeeze(0) if self._is_sparse else self.X[idx]
        return torch.as_tensor(row, dtype=torch.float32), self.y[idx]


class NewsClassifierMLP(nn.Module):
    """Lightweight CPU-friendly MLP classifier over TF-IDF features.

    Uses LayerNorm instead of BatchNorm1d so batch_size=1 inference and ONNX
    dynamic-batch exports remain numerically consistent without running-stat drift.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 4,
        hidden_dims: Sequence[int] = (256, 128),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes

        layers: list[nn.Module] = []
        in_features = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


@dataclass
class TrainingHistory:
    """Per-epoch training metrics."""

    train_losses: list[float] = field(default_factory=list)
    cal_accuracies: list[float] = field(default_factory=list)


def set_reproducible_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_classifier(
    X_train: np.ndarray | object,
    y_train: np.ndarray,
    X_cal: np.ndarray | object | None = None,
    y_cal: np.ndarray | None = None,
    hidden_dims: Sequence[int] = (256, 128),
    dropout: float = 0.25,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 128,
    epochs: int = 6,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[NewsClassifierMLP, TrainingHistory]:
    """Train NewsClassifierMLP on TF-IDF features using AdamW and CrossEntropyLoss."""
    set_reproducible_seed(seed)

    input_dim = X_train.shape[1]
    num_classes = int(np.max(y_train)) + 1
    model = NewsClassifierMLP(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)

    train_ds = SparseFeatureDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    history = TrainingHistory()

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            batch_n = targets.size(0)
            running_loss += float(loss.item()) * batch_n
            total_samples += batch_n

        epoch_loss = running_loss / max(total_samples, 1)
        history.train_losses.append(epoch_loss)

        if X_cal is not None and y_cal is not None:
            cal_logits = predict_logits(model, X_cal, batch_size=256, device=device)
            cal_eval = evaluate_predictions(cal_logits, y_cal)
            history.cal_accuracies.append(float(cal_eval["accuracy"]))

    model.eval()
    return model, history


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    X: np.ndarray | object,
    batch_size: int = 256,
    device: str = "cpu",
) -> np.ndarray:
    """Run batched forward pass and return float32 logits."""
    model.eval()
    dummy_y = np.zeros(X.shape[0], dtype=np.int64)
    loader = DataLoader(SparseFeatureDataset(X, dummy_y), batch_size=batch_size, shuffle=False)

    chunks: list[np.ndarray] = []
    for features, _ in loader:
        features = features.to(device)
        out = model(features)
        chunks.append(out.cpu().numpy().astype(np.float32))

    if not chunks:
        return np.empty((0, getattr(model, "num_classes", 4)), dtype=np.float32)
    return np.vstack(chunks)


def evaluate_predictions(
    logits: np.ndarray,
    y_true: np.ndarray,
    temperature: float = 1.0,
) -> dict[str, object]:
    """Compute calibrated probabilities, predictions, accuracy, and macro-F1."""
    probs = softmax_numpy(logits, temperature=temperature)
    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    return {
        "logits": logits,
        "probs": probs,
        "preds": preds,
        "accuracy": acc,
        "macro_f1": macro_f1,
    }


def save_pytorch_checkpoint(
    model: NewsClassifierMLP,
    path: str | Path,
    temperature: float = 1.0,
) -> Path:
    """Save PyTorch weights, architecture config, and learned temperature."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    hidden_dims = [
        module.out_features
        for module in model.network
        if isinstance(module, nn.Linear)
    ][:-1]
    payload = {
        "state_dict": model.state_dict(),
        "input_dim": model.input_dim,
        "num_classes": model.num_classes,
        "hidden_dims": hidden_dims,
        "temperature": float(temperature),
    }
    torch.save(payload, target)
    return target


def load_pytorch_checkpoint(
    path: str | Path,
    device: str = "cpu",
) -> tuple[NewsClassifierMLP, float]:
    """Restore NewsClassifierMLP and temperature scalar from checkpoint."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    model = NewsClassifierMLP(
        input_dim=int(payload["input_dim"]),
        num_classes=int(payload["num_classes"]),
        hidden_dims=tuple(payload["hidden_dims"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, float(payload.get("temperature", 1.0))
