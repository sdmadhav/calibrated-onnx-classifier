"""ONNX export, INT8 dynamic quantization (with PyTorch fallback), and runtime inference."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
import inspect
import logging

import numpy as np
import torch
from torch import nn

from src.calibration import TemperatureScaler, softmax_numpy

logger = logging.getLogger(__name__)

BackendType = Literal[
    "pytorch_fp32",
    "pytorch_calibrated",
    "pytorch_quantized",
    "onnx_fp32",
    "onnx_int8",
]


def export_to_onnx(
    model: nn.Module,
    input_dim: int,
    onnx_path: str | Path,
    opset_version: int = 17,
) -> Path:
    """Export a PyTorch model (or TemperatureScaler wrapping it) to ONNX with dynamic batching."""
    target = Path(onnx_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = model.to("cpu").eval()
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)

    export_kwargs: dict[str, object] = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["features"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "features": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    }

    # Prefer classic TorchScript ONNX exporter when available to avoid extra runtime dependencies.
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            cpu_model,
            (dummy_input,),
            str(target),
            **export_kwargs,
        )

    return target


def quantize_onnx_model(
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
) -> Path | None:
    """Apply dynamic INT8 weight quantization to an ONNX graph using ONNX Runtime."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

        target = Path(int8_onnx_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        quantize_dynamic(
            model_input=str(fp32_onnx_path),
            model_output=str(target),
            weight_type=QuantType.QInt8,
        )
        return target
    except Exception as exc:
        logger.warning(
            "ONNX Runtime dynamic quantization unavailable (%s); use PyTorch dynamic quantization fallback.",
            exc,
        )
        return None


def quantize_pytorch_dynamic(model: nn.Module) -> nn.Module:
    """Fallback CPU INT8 dynamic quantization for PyTorch nn.Linear layers."""
    cpu_model = model.to("cpu").eval()
    return torch.ao.quantization.quantize_dynamic(
        cpu_model,
        {nn.Linear},
        dtype=torch.qint8,
    )


class OnnxInferenceSession:
    """Thin CPU wrapper around onnxruntime.InferenceSession."""

    def __init__(self, onnx_path: str | Path, intra_op_num_threads: int = 1) -> None:
        import onnxruntime as ort  # type: ignore

        options = ort.SessionOptions()
        options.intra_op_num_threads = intra_op_num_threads
        options.inter_op_num_threads = 1
        self.onnx_path = Path(onnx_path)
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict_logits(self, features: np.ndarray) -> np.ndarray:
        """Run CPU ONNX Runtime inference on float32 dense features."""
        arr = np.ascontiguousarray(features, dtype=np.float32)
        outputs = self.session.run([self.output_name], {self.input_name: arr})
        return np.asarray(outputs[0], dtype=np.float32)

    def predict_proba(self, features: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Run inference and apply softmax with optional external temperature."""
        logits = self.predict_logits(features)
        return softmax_numpy(logits, temperature=temperature)


@torch.no_grad()
def predict_pytorch_logits(model: nn.Module, features: np.ndarray) -> np.ndarray:
    """Run CPU PyTorch inference on float32 dense features."""
    model.eval()
    tensor = torch.as_tensor(features, dtype=torch.float32)
    return model(tensor).cpu().numpy().astype(np.float32)


def export_and_quantize_pipeline(
    base_model: nn.Module,
    temperature: float,
    input_dim: int,
    output_dir: str | Path,
) -> dict[str, object]:
    """Export calibrated PyTorch model to ONNX FP32 and produce quantized artifact."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    calibrated_model = TemperatureScaler(
        base_model=base_model,
        init_temperature=temperature,
    ).eval()

    onnx_fp32_path = export_to_onnx(
        model=calibrated_model,
        input_dim=input_dim,
        onnx_path=out_dir / "model_calibrated_fp32.onnx",
    )
    onnx_int8_path = quantize_onnx_model(
        fp32_onnx_path=onnx_fp32_path,
        int8_onnx_path=out_dir / "model_calibrated_int8.onnx",
    )

    quantized_pt_model = quantize_pytorch_dynamic(calibrated_model)
    return {
        "calibrated_model": calibrated_model,
        "onnx_fp32_path": onnx_fp32_path,
        "onnx_int8_path": onnx_int8_path,
        "quantized_pytorch_model": quantized_pt_model,
    }


def run_inference(
    features: np.ndarray,
    backend: BackendType = "onnx_fp32",
    pytorch_model: nn.Module | None = None,
    onnx_session: OnnxInferenceSession | None = None,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Unified inference entrypoint returning (logits, probabilities)."""
    if backend in ("onnx_fp32", "onnx_int8"):
        if onnx_session is None:
            raise ValueError(f"onnx_session is required for backend '{backend}'.")
        logits = onnx_session.predict_logits(features)
        # Note: if the exported ONNX graph already embeds TemperatureScaler, pass temperature=1.0.
        probs = softmax_numpy(logits, temperature=temperature)
        return logits, probs

    if pytorch_model is None:
        raise ValueError(f"pytorch_model is required for backend '{backend}'.")
    logits = predict_pytorch_logits(pytorch_model, features)
    probs = softmax_numpy(logits, temperature=temperature)
    return logits, probs
