"""Numerical parity tests between PyTorch and exported ONNX / quantized models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.calibration import TemperatureScaler
from src.export_quantize import (
    OnnxInferenceSession,
    export_to_onnx,
    predict_pytorch_logits,
    quantize_onnx_model,
    quantize_pytorch_dynamic,
)
from src.model_pytorch import NewsClassifierMLP


@pytest.mark.parametrize("batch_size", [1, 16])
def test_onnx_fp32_matches_pytorch_within_tolerance(
    tmp_path: Path,
    batch_size: int,
) -> None:
    """Exported calibrated ONNX FP32 model matches PyTorch logits across dynamic batches."""
    torch.manual_seed(42)
    input_dim = 128
    base_model = NewsClassifierMLP(input_dim=input_dim, num_classes=4, hidden_dims=(64, 32))
    calibrated_model = TemperatureScaler(base_model=base_model, init_temperature=1.65).eval()

    onnx_path = export_to_onnx(
        model=calibrated_model,
        input_dim=input_dim,
        onnx_path=tmp_path / "calibrated_fp32.onnx",
    )
    session = OnnxInferenceSession(onnx_path)

    rng = np.random.default_rng(99 + batch_size)
    features = rng.normal(size=(batch_size, input_dim)).astype(np.float32)

    pt_logits = predict_pytorch_logits(calibrated_model, features)
    onnx_logits = session.predict_logits(features)

    assert onnx_logits.shape == pt_logits.shape
    np.testing.assert_allclose(onnx_logits, pt_logits, rtol=1e-4, atol=1e-4)
    assert np.array_equal(np.argmax(onnx_logits, axis=1), np.argmax(pt_logits, axis=1))


def test_quantized_model_preserves_reasonable_parity(tmp_path: Path) -> None:
    """Quantized ONNX INT8 (or PyTorch dynamic fallback) keeps high top-1 agreement."""
    torch.manual_seed(7)
    input_dim = 64
    base_model = NewsClassifierMLP(input_dim=input_dim, num_classes=4, hidden_dims=(64, 32))
    calibrated_model = TemperatureScaler(base_model=base_model, init_temperature=1.3).eval()

    fp32_path = export_to_onnx(
        model=calibrated_model,
        input_dim=input_dim,
        onnx_path=tmp_path / "fp32.onnx",
    )
    int8_path = quantize_onnx_model(fp32_path, tmp_path / "int8.onnx")

    rng = np.random.default_rng(21)
    features = rng.normal(size=(32, input_dim)).astype(np.float32)
    pt_logits = predict_pytorch_logits(calibrated_model, features)

    if int8_path is not None and int8_path.exists():
        int8_session = OnnxInferenceSession(int8_path)
        quant_logits = int8_session.predict_logits(features)
    else:
        quant_pt = quantize_pytorch_dynamic(calibrated_model)
        quant_logits = predict_pytorch_logits(quant_pt, features)

    assert quant_logits.shape == pt_logits.shape
    agreement = float(
        np.mean(np.argmax(quant_logits, axis=1) == np.argmax(pt_logits, axis=1))
    )
    assert agreement >= 0.85
