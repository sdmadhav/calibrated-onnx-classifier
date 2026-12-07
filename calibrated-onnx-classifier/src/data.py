"""Dataset loading, deterministic splitting, and leak-free TF-IDF vectorization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import logging
import random

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from src import AG_NEWS_LABELS

logger = logging.getLogger(__name__)

_SYNTHETIC_TEMPLATES: dict[int, list[str]] = {
    0: [
        "Diplomatic summit in {city} addresses international trade tariffs and border security.",
        "United Nations assembly votes on humanitarian aid package for {region} crisis.",
        "Prime minister meets foreign ministers in {city} to negotiate peace treaty.",
        "Parliament debates new energy policy ahead of regional elections in {region}.",
        "Embassy officials confirm bilateral defense agreement signed in {city}.",
        "International court issues ruling on maritime boundary dispute near {region}.",
    ],
    1: [
        "Championship finals end in dramatic overtime victory as {team} claims title.",
        "Star striker scores hat-trick to lift {team} into playoff semifinals.",
        "Olympic sprinter breaks world record in 200-meter dash at {city} stadium.",
        "Head coach announces starting lineup ahead of crucial league match against {team}.",
        "Tennis champion advances to grand slam quarterfinals after straight-sets win.",
        "Basketball franchise signs veteran point guard to three-year contract extension.",
    ],
    2: [
        "Central bank holds benchmark interest rates steady amid cooling inflation data.",
        "Quarterly earnings beat Wall Street estimates as retail revenue climbs {pct} percent.",
        "Global equity markets rally following strong manufacturing and payroll reports.",
        "Logistics conglomerate announces {pct} billion dollar acquisition of shipping rival.",
        "Crude oil futures edge higher as supply forecasts tighten for third quarter.",
        "Automaker expands electric vehicle factory investment in {region} industrial hub.",
    ],
    3: [
        "Semiconductor lab unveils next-generation neural accelerator chip built on 3nm node.",
        "Open-source compiler update slashes inference latency on edge CPU hardware.",
        "Space telescope captures high-resolution infrared spectrum of distant exoplanet.",
        "Cybersecurity researchers patch critical zero-day vulnerability in kernel driver.",
        "Quantum computing startup demonstrates error-corrected logical qubit gate.",
        "Cloud database engine introduces vectorized execution for analytical queries.",
    ],
}

_CITIES = ["Geneva", "Tokyo", "Berlin", "Ottawa", "Brussels", "Singapore", "Vienna"]
_REGIONS = ["Nordic", "Andean", "Mediterranean", "Baltic", "Pacific", "Alpine"]
_TEAMS = ["United FC", "Metro Rockets", "Harbor Sharks", "Apex Lions", "Valley Hawks"]
_PCTS = ["4.2", "7.8", "12.5", "3.1", "9.4", "15.0"]


@dataclass
class DatasetBundle:
    """Container for split matrices, labels, fitted vectorizer, and metadata."""

    X_train: csr_matrix
    y_train: np.ndarray
    X_cal: csr_matrix
    y_cal: np.ndarray
    X_test: csr_matrix
    y_test: np.ndarray
    vectorizer: TfidfVectorizer
    label_names: list[str]
    source: str
    raw_test_texts: list[str]


def generate_synthetic_ag_news(
    n_train: int = 2400,
    n_test: int = 600,
    seed: int = 42,
) -> tuple[list[str], list[int], list[str], list[int]]:
    """Generate deterministic synthetic news headlines matching AG News classes."""
    rng = random.Random(seed)

    def _build_split(count: int) -> tuple[list[str], list[int]]:
        texts: list[str] = []
        labels: list[int] = []
        for idx in range(count):
            label = idx % len(AG_NEWS_LABELS)
            template = rng.choice(_SYNTHETIC_TEMPLATES[label])
            text = template.format(
                city=rng.choice(_CITIES),
                region=rng.choice(_REGIONS),
                team=rng.choice(_TEAMS),
                pct=rng.choice(_PCTS),
            )
            # Add slight lexical variation so splits remain non-trivial
            if idx % 3 == 0:
                text = f"{text} Analysts monitor developments closely."
            elif idx % 3 == 1:
                text = f"Breaking report: {text}"
            texts.append(text)
            labels.append(label)
        paired = list(zip(texts, labels))
        rng.shuffle(paired)
        shuffled_texts, shuffled_labels = zip(*paired)
        return list(shuffled_texts), list(shuffled_labels)

    train_texts, train_labels = _build_split(n_train)
    test_texts, test_labels = _build_split(n_test)
    return train_texts, train_labels, test_texts, test_labels


def _load_raw_splits(
    max_train_samples: int | None,
    max_test_samples: int | None,
    seed: int,
    force_synthetic: bool = False,
) -> tuple[list[str], list[int], list[str], list[int], str]:
    """Load AG News from Hugging Face datasets or fall back deterministically."""
    if not force_synthetic:
        try:
            from datasets import load_dataset  # type: ignore

            dataset = load_dataset("fancyzhx/ag_news")
            train_ds = dataset["train"].shuffle(seed=seed)
            test_ds = dataset["test"].shuffle(seed=seed)

            if max_train_samples is not None:
                train_ds = train_ds.select(range(min(max_train_samples, len(train_ds))))
            if max_test_samples is not None:
                test_ds = test_ds.select(range(min(max_test_samples, len(test_ds))))

            return (
                list(train_ds["text"]),
                [int(x) for x in train_ds["label"]],
                list(test_ds["text"]),
                [int(x) for x in test_ds["label"]],
                "fancyzhx/ag_news",
            )
        except Exception as exc:  # pragma: no cover - triggered when offline
            logger.warning(
                "Falling back to deterministic synthetic dataset (%s).", exc
            )

    n_train = max_train_samples if max_train_samples is not None else 2400
    n_test = max_test_samples if max_test_samples is not None else 600
    train_texts, train_labels, test_texts, test_labels = generate_synthetic_ag_news(
        n_train=n_train,
        n_test=n_test,
        seed=seed,
    )
    return train_texts, train_labels, test_texts, test_labels, "synthetic_fallback"


def load_and_prepare_data(
    max_train_samples: int | None = 8000,
    max_test_samples: int | None = 2000,
    cal_ratio: float = 0.2,
    max_features: int = 5000,
    seed: int = 42,
    force_synthetic: bool = False,
) -> DatasetBundle:
    """Load AG News, split into train/calibration/test, and fit TF-IDF on train only.

    Args:
        max_train_samples: Optional cap on total train+calibration samples.
        max_test_samples: Optional cap on test samples.
        cal_ratio: Fraction of training pool reserved for held-out temperature scaling.
        max_features: Vocabulary size cap for TF-IDF vectorizer.
        seed: Random seed for reproducible shuffling and stratification.
        force_synthetic: If True, skip Hugging Face Hub and use deterministic synthetic data.
    """
    if not 0.05 <= cal_ratio <= 0.5:
        raise ValueError("cal_ratio must be between 0.05 and 0.5.")

    raw_train_texts, raw_train_labels, raw_test_texts, raw_test_labels, source = (
        _load_raw_splits(
            max_train_samples=max_train_samples,
            max_test_samples=max_test_samples,
            seed=seed,
            force_synthetic=force_synthetic,
        )
    )

    train_texts, cal_texts, y_train_list, y_cal_list = train_test_split(
        raw_train_texts,
        raw_train_labels,
        test_size=cal_ratio,
        random_state=seed,
        stratify=raw_train_labels,
    )

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
        dtype=np.float32,
    )

    # Fit strictly on the training split to prevent calibration/test leakage.
    X_train = vectorizer.fit_transform(train_texts).astype(np.float32)
    X_cal = vectorizer.transform(cal_texts).astype(np.float32)
    X_test = vectorizer.transform(raw_test_texts).astype(np.float32)

    return DatasetBundle(
        X_train=X_train,
        y_train=np.asarray(y_train_list, dtype=np.int64),
        X_cal=X_cal,
        y_cal=np.asarray(y_cal_list, dtype=np.int64),
        X_test=X_test,
        y_test=np.asarray(raw_test_labels, dtype=np.int64),
        vectorizer=vectorizer,
        label_names=list(AG_NEWS_LABELS),
        source=source,
        raw_test_texts=raw_test_texts,
    )


def save_vectorizer(vectorizer: TfidfVectorizer, path: str | Path) -> Path:
    """Persist fitted TF-IDF vectorizer to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, target)
    return target


def load_vectorizer(path: str | Path) -> TfidfVectorizer:
    """Load persisted TF-IDF vectorizer from disk."""
    return joblib.load(Path(path))


def vectorize_texts(vectorizer: TfidfVectorizer, texts: list[str]) -> np.ndarray:
    """Transform raw text strings into a dense float32 feature matrix."""
    sparse_features: Any = vectorizer.transform(texts)
    return sparse_features.toarray().astype(np.float32)
