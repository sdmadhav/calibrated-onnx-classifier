"""FastAPI inference service with Pydantic schemas and calibrated ONNX serving."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
import os
import time

from fastapi import FastAPI, HTTPException
import numpy as np
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
import torch

from src import AG_NEWS_LABELS
from src.calibration import TemperatureScaler, softmax_numpy
from src.data import (
    load_and_prepare_data,
    load_vectorizer,
    save_vectorizer,
    vectorize_texts,
)
from src.export_quantize import (
    OnnxInferenceSession,
    export_to_onnx,
    quantize_onnx_model,
)
from src.model_pytorch import (
    NewsClassifierMLP,
    load_pytorch_checkpoint,
    predict_logits,
    save_pytorch_checkpoint,
    train_classifier,
)


class PredictRequest(BaseModel):
    """Input payload for batch news headline classification."""

    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=128,
        description="List of news headlines or short articles to classify.",
    )


class PredictionItem(BaseModel):
    """Single headline prediction with calibrated probabilities and edge-case flag."""

    text: str
    predicted_label: str
    class_index: int
    probabilities: dict[str, float]
    confidence: float
    is_empty_input: bool = False


class PredictResponse(BaseModel):
    """Batch prediction response including calibrated temperature and latency."""

    predictions: list[PredictionItem]
    temperature: float
    backend: str
    latency_ms: float


class HealthResponse(BaseModel):
    """Service readiness metadata."""

    status: str
    model_loaded: bool
    backend: str
    temperature: float
    num_classes: int


@dataclass
class ServingBundle:
    """In-memory serving artifacts used by FastAPI handlers."""

    vectorizer: TfidfVectorizer
    label_names: list[str]
    temperature: float
    backend: str
    onnx_session: OnnxInferenceSession | None = None
    pytorch_model: NewsClassifierMLP | None = None


_runtime_bundle: ServingBundle | None = None


def set_runtime_bundle(bundle: ServingBundle | None) -> None:
    """Override the active serving bundle (useful for tests and custom deployments)."""
    global _runtime_bundle
    _runtime_bundle = bundle


def build_or_load_serving_bundle(
    artifact_dir: str | Path | None = None,
) -> ServingBundle:
    """Load persisted ONNX/PyTorch artifacts or train a fast baseline if missing."""
    base_dir = Path(artifact_dir or os.environ.get("ARTIFACT_DIR", "artifacts"))
    vec_path = base_dir / "tfidf_vectorizer.joblib"
    pt_path = base_dir / "news_mlp.pt"
    onnx_int8_path = base_dir / "model_calibrated_int8.onnx"
    onnx_fp32_path = base_dir / "model_calibrated_fp32.onnx"

    if vec_path.exists() and pt_path.exists() and (onnx_int8_path.exists() or onnx_fp32_path.exists()):
        vectorizer = load_vectorizer(vec_path)
        pt_model, temperature = load_pytorch_checkpoint(pt_path)
        if onnx_int8_path.exists():
            session = OnnxInferenceSession(onnx_int8_path)
            backend = "onnx_int8"
        else:
            session = OnnxInferenceSession(onnx_fp32_path)
            backend = "onnx_fp32"
        return ServingBundle(
            vectorizer=vectorizer,
            label_names=list(AG_NEWS_LABELS),
            temperature=temperature,
            backend=backend,
            onnx_session=session,
            pytorch_model=pt_model,
        )

    # Train a fast, deterministic model so the API works immediately out-of-the-box.
    bundle = load_and_prepare_data(
        max_train_samples=3000,
        max_test_samples=600,
        max_features=3000,
        seed=42,
    )
    model, _ = train_classifier(
        bundle.X_train,
        bundle.y_train,
        bundle.X_cal,
        bundle.y_cal,
        epochs=5,
        seed=42,
    )
    cal_logits = predict_logits(model, bundle.X_cal)
    scaler = TemperatureScaler(base_model=model)
    scaler.fit(cal_logits, bundle.y_cal)
    temperature = scaler.temperature

    base_dir.mkdir(parents=True, exist_ok=True)
    save_vectorizer(bundle.vectorizer, vec_path)
    save_pytorch_checkpoint(model, pt_path, temperature=temperature)

    try:
        export_to_onnx(scaler.eval(), input_dim=bundle.X_train.shape[1], onnx_path=onnx_fp32_path)
        quantized = quantize_onnx_model(onnx_fp32_path, onnx_int8_path)
        if quantized is not None and quantized.exists():
            return ServingBundle(
                vectorizer=bundle.vectorizer,
                label_names=bundle.label_names,
                temperature=temperature,
                backend="onnx_int8",
                onnx_session=OnnxInferenceSession(quantized),
                pytorch_model=model,
            )
        return ServingBundle(
            vectorizer=bundle.vectorizer,
            label_names=bundle.label_names,
            temperature=temperature,
            backend="onnx_fp32",
            onnx_session=OnnxInferenceSession(onnx_fp32_path),
            pytorch_model=model,
        )
    except Exception:
        return ServingBundle(
            vectorizer=bundle.vectorizer,
            label_names=bundle.label_names,
            temperature=temperature,
            backend="pytorch_calibrated",
            onnx_session=None,
            pytorch_model=model,
        )


def get_runtime_bundle() -> ServingBundle:
    """Lazily initialize and return the active serving bundle."""
    global _runtime_bundle
    if _runtime_bundle is None:
        _runtime_bundle = build_or_load_serving_bundle()
    return _runtime_bundle


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_runtime_bundle()
    yield


app = FastAPI(
    title="Calibrated ONNX News Classifier API",
    version="0.1.0",
    description="Temperature-scaled PyTorch/ONNX classifier over AG News headlines.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return readiness status, active inference backend, and calibrated temperature."""
    bundle = get_runtime_bundle()
    return HealthResponse(
        status="ok",
        model_loaded=True,
        backend=bundle.backend,
        temperature=round(bundle.temperature, 6),
        num_classes=len(bundle.label_names),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Classify a batch of news texts with calibrated confidence scores."""
    bundle = get_runtime_bundle()
    if not request.texts:
        raise HTTPException(status_code=422, detail="'texts' must contain at least one item.")

    start_time = time.perf_counter()

    non_empty_indices: list[int] = []
    non_empty_texts: list[str] = []
    for idx, text in enumerate(request.texts):
        if text is not None and text.strip():
            non_empty_indices.append(idx)
            non_empty_texts.append(text.strip())

    # Pre-fill uniform probabilities for any empty/whitespace-only inputs.
    num_classes = len(bundle.label_names)
    uniform_prob = 1.0 / float(num_classes)
    probs_by_idx: dict[int, np.ndarray] = {}

    if non_empty_texts:
        features = vectorize_texts(bundle.vectorizer, non_empty_texts)
        if bundle.onnx_session is not None:
            # Exported ONNX graph already embeds TemperatureScaler scaling.
            scaled_logits = bundle.onnx_session.predict_logits(features)
            probs = softmax_numpy(scaled_logits, temperature=1.0)
        elif bundle.pytorch_model is not None:
            with torch.no_grad():
                logits = (
                    bundle.pytorch_model(torch.as_tensor(features, dtype=torch.float32))
                    .cpu()
                    .numpy()
                )
            probs = softmax_numpy(logits, temperature=bundle.temperature)
        else:
            raise HTTPException(status_code=503, detail="No inference backend available.")

        for pos, orig_idx in enumerate(non_empty_indices):
            probs_by_idx[orig_idx] = probs[pos]

    items: list[PredictionItem] = []
    for idx, original_text in enumerate(request.texts):
        if idx not in probs_by_idx:
            uniform_map = {label: uniform_prob for label in bundle.label_names}
            items.append(
                PredictionItem(
                    text=original_text,
                    predicted_label="Uncertain (Empty Input)",
                    class_index=-1,
                    probabilities=uniform_map,
                    confidence=uniform_prob,
                    is_empty_input=True,
                )
            )
            continue

        row_probs = probs_by_idx[idx]
        class_idx = int(np.argmax(row_probs))
        prob_map = {
            label: round(float(row_probs[c]), 6)
            for c, label in enumerate(bundle.label_names)
        }
        items.append(
            PredictionItem(
                text=original_text,
                predicted_label=bundle.label_names[class_idx],
                class_index=class_idx,
                probabilities=prob_map,
                confidence=round(float(row_probs[class_idx]), 6),
                is_empty_input=False,
            )
        )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return PredictResponse(
        predictions=items,
        temperature=round(bundle.temperature, 6),
        backend=bundle.backend,
        latency_ms=round(elapsed_ms, 3),
    )
