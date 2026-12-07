"""FastAPI endpoint tests for /health, /predict, and edge-case input handling."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from src.api import ServingBundle, app, set_runtime_bundle
from src.calibration import TemperatureScaler
from src.data import load_and_prepare_data
from src.export_quantize import OnnxInferenceSession, export_to_onnx
from src.model_pytorch import predict_logits, train_classifier


@pytest.fixture(scope="module")
def client_with_bundle(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    """Configure a fast deterministic ONNX serving bundle for API tests."""
    tmp_dir: Path = tmp_path_factory.mktemp("api_artifacts")
    data = load_and_prepare_data(
        max_train_samples=400,
        max_test_samples=80,
        max_features=500,
        seed=42,
        force_synthetic=True,
    )
    model, _ = train_classifier(
        data.X_train,
        data.y_train,
        data.X_cal,
        data.y_cal,
        hidden_dims=(64, 32),
        epochs=4,
        seed=42,
    )
    cal_logits = predict_logits(model, data.X_cal)
    scaler = TemperatureScaler(base_model=model)
    scaler.fit(cal_logits, data.y_cal)

    onnx_path = export_to_onnx(
        scaler.eval(),
        input_dim=data.X_train.shape[1],
        onnx_path=tmp_dir / "api_test.onnx",
    )
    bundle = ServingBundle(
        vectorizer=data.vectorizer,
        label_names=data.label_names,
        temperature=scaler.temperature,
        backend="onnx_fp32",
        onnx_session=OnnxInferenceSession(onnx_path),
        pytorch_model=model,
    )
    set_runtime_bundle(bundle)

    with TestClient(app) as test_client:
        yield test_client

    set_runtime_bundle(None)


def test_health_endpoint(client_with_bundle: TestClient) -> None:
    """GET /health returns readiness state, backend name, and positive temperature."""
    response = client_with_bundle.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["backend"] == "onnx_fp32"
    assert payload["temperature"] > 0.0
    assert payload["num_classes"] == 4


def test_predict_valid_headlines(client_with_bundle: TestClient) -> None:
    """POST /predict returns calibrated probabilities summing to 1 and valid labels."""
    response = client_with_bundle.post(
        "/predict",
        json={
            "texts": [
                "Central bank holds benchmark interest rates steady amid cooling inflation data.",
                "Star striker scores hat-trick to lift United FC into playoff semifinals.",
            ]
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["predictions"]) == 2
    assert payload["latency_ms"] >= 0.0
    assert payload["temperature"] > 0.0

    for item in payload["predictions"]:
        assert item["is_empty_input"] is False
        assert 0 <= item["class_index"] <= 3
        assert item["predicted_label"] in {"World", "Sports", "Business", "Sci/Tech"}
        prob_sum = sum(item["probabilities"].values())
        assert prob_sum == pytest.approx(1.0, abs=1e-4)
        assert item["confidence"] == pytest.approx(
            max(item["probabilities"].values()), abs=1e-5
        )


def test_predict_handles_whitespace_and_mixed_inputs(
    client_with_bundle: TestClient,
) -> None:
    """Empty/whitespace strings are handled gracefully without raising 500 errors."""
    response = client_with_bundle.post(
        "/predict",
        json={"texts": ["   ", "", "Space telescope captures infrared exoplanet spectrum."]},
    )
    assert response.status_code == 200
    preds = response.json()["predictions"]
    assert len(preds) == 3

    assert preds[0]["is_empty_input"] is True
    assert preds[0]["class_index"] == -1
    assert preds[0]["confidence"] == pytest.approx(0.25, abs=1e-6)

    assert preds[1]["is_empty_input"] is True
    assert preds[2]["is_empty_input"] is False
    assert 0 <= preds[2]["class_index"] <= 3


def test_predict_rejects_empty_list(client_with_bundle: TestClient) -> None:
    """POST /predict rejects empty texts list via Pydantic validation (422)."""
    response = client_with_bundle.post("/predict", json={"texts": []})
    assert response.status_code == 422
