"""CPU benchmark comparing PyTorch FP32, Calibrated PyTorch, ONNX FP32, and INT8."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time
from typing import Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration import (
    TemperatureScaler,
    compute_brier_score,
    compute_ece,
    softmax_numpy,
)
from src.data import load_and_prepare_data, save_vectorizer
from src.export_quantize import (
    OnnxInferenceSession,
    export_to_onnx,
    predict_pytorch_logits,
    quantize_onnx_model,
    quantize_pytorch_dynamic,
)
from src.model_pytorch import (
    evaluate_predictions,
    predict_logits,
    save_pytorch_checkpoint,
    train_classifier,
)


def measure_latency_percentiles(
    infer_fn: Callable[[np.ndarray], np.ndarray],
    samples: np.ndarray,
    n_warmup: int = 30,
    n_runs: int = 200,
) -> tuple[float, float]:
    """Measure single-sample (batch=1) CPU inference p50 and p95 latency in ms."""
    n_total = len(samples)
    for i in range(n_warmup):
        infer_fn(samples[i % n_total : (i % n_total) + 1])

    latencies_ms: list[float] = []
    for i in range(n_runs):
        row = samples[i % n_total : (i % n_total) + 1]
        t0 = time.perf_counter()
        _ = infer_fn(row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    return p50, p95


def run_benchmark(
    max_train_samples: int = 8000,
    max_test_samples: int = 2000,
    max_features: int = 5000,
    epochs: int = 6,
    n_warmup: int = 30,
    n_runs: int = 200,
    seed: int = 42,
    force_synthetic: bool = False,
    output_csv: Path = REPO_ROOT / "eval" / "ablation_table.csv",
) -> list[dict[str, object]]:
    """Train, calibrate, export, benchmark, and save ablation metrics to CSV."""
    bundle = load_and_prepare_data(
        max_train_samples=max_train_samples,
        max_test_samples=max_test_samples,
        max_features=max_features,
        seed=seed,
        force_synthetic=force_synthetic,
    )
    model, _ = train_classifier(
        bundle.X_train,
        bundle.y_train,
        bundle.X_cal,
        bundle.y_cal,
        epochs=epochs,
        seed=seed,
    )

    cal_logits = predict_logits(model, bundle.X_cal)
    scaler = TemperatureScaler(base_model=model)
    scaler.fit(cal_logits, bundle.y_cal)
    temperature = scaler.temperature

    artifact_dir = REPO_ROOT / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    save_vectorizer(bundle.vectorizer, artifact_dir / "tfidf_vectorizer.joblib")
    save_pytorch_checkpoint(model, artifact_dir / "news_mlp.pt", temperature=temperature)

    onnx_fp32_path = export_to_onnx(
        scaler.eval(),
        input_dim=bundle.X_train.shape[1],
        onnx_path=artifact_dir / "model_calibrated_fp32.onnx",
    )
    onnx_int8_path = quantize_onnx_model(
        onnx_fp32_path,
        artifact_dir / "model_calibrated_int8.onnx",
    )

    X_test_dense = bundle.X_test.toarray().astype(np.float32)

    # 1. PyTorch FP32 (Uncalibrated)
    pt_uncal_logits = predict_pytorch_logits(model, X_test_dense)
    pt_uncal_eval = evaluate_predictions(pt_uncal_logits, bundle.y_test, temperature=1.0)
    pt_uncal_ece, _ = compute_ece(pt_uncal_eval["probs"], bundle.y_test)
    pt_uncal_brier = compute_brier_score(pt_uncal_eval["probs"], bundle.y_test)
    pt_uncal_p50, pt_uncal_p95 = measure_latency_percentiles(
        lambda x: softmax_numpy(predict_pytorch_logits(model, x), temperature=1.0),
        X_test_dense,
        n_warmup=n_warmup,
        n_runs=n_runs,
    )

    # 2. PyTorch FP32 (Calibrated)
    pt_cal_eval = evaluate_predictions(pt_uncal_logits, bundle.y_test, temperature=temperature)
    pt_cal_ece, _ = compute_ece(pt_cal_eval["probs"], bundle.y_test)
    pt_cal_brier = compute_brier_score(pt_cal_eval["probs"], bundle.y_test)
    pt_cal_p50, pt_cal_p95 = measure_latency_percentiles(
        lambda x: softmax_numpy(predict_pytorch_logits(scaler, x), temperature=1.0),
        X_test_dense,
        n_warmup=n_warmup,
        n_runs=n_runs,
    )

    # 3. ONNX FP32 (Calibrated)
    onnx_fp32_session = OnnxInferenceSession(onnx_fp32_path)
    onnx_fp32_logits = onnx_fp32_session.predict_logits(X_test_dense)
    onnx_fp32_eval = evaluate_predictions(onnx_fp32_logits, bundle.y_test, temperature=1.0)
    onnx_fp32_ece, _ = compute_ece(onnx_fp32_eval["probs"], bundle.y_test)
    onnx_fp32_brier = compute_brier_score(onnx_fp32_eval["probs"], bundle.y_test)
    onnx_fp32_p50, onnx_fp32_p95 = measure_latency_percentiles(
        lambda x: softmax_numpy(onnx_fp32_session.predict_logits(x), temperature=1.0),
        X_test_dense,
        n_warmup=n_warmup,
        n_runs=n_runs,
    )

    # 4. Quantized INT8 (ONNX INT8 preferred, PyTorch dynamic INT8 fallback)
    if onnx_int8_path is not None and onnx_int8_path.exists():
        quant_name = "ONNX INT8 Dynamic (Calibrated)"
        onnx_int8_session = OnnxInferenceSession(onnx_int8_path)
        quant_logits = onnx_int8_session.predict_logits(X_test_dense)
        quant_infer_fn = lambda x: softmax_numpy(
            onnx_int8_session.predict_logits(x), temperature=1.0
        )
    else:
        quant_name = "PyTorch INT8 Dynamic (Calibrated)"
        quant_pt_model = quantize_pytorch_dynamic(scaler)
        quant_logits = predict_pytorch_logits(quant_pt_model, X_test_dense)
        quant_infer_fn = lambda x: softmax_numpy(
            predict_pytorch_logits(quant_pt_model, x), temperature=1.0
        )

    quant_eval = evaluate_predictions(quant_logits, bundle.y_test, temperature=1.0)
    quant_ece, _ = compute_ece(quant_eval["probs"], bundle.y_test)
    quant_brier = compute_brier_score(quant_eval["probs"], bundle.y_test)
    quant_p50, quant_p95 = measure_latency_percentiles(
        quant_infer_fn,
        X_test_dense,
        n_warmup=n_warmup,
        n_runs=n_runs,
    )

    rows: list[dict[str, object]] = [
        {
            "model_variant": "PyTorch FP32 (Uncalibrated)",
            "temperature": 1.000,
            "accuracy": round(float(pt_uncal_eval["accuracy"]), 4),
            "macro_f1": round(float(pt_uncal_eval["macro_f1"]), 4),
            "ece": round(pt_uncal_ece, 4),
            "brier_score": round(pt_uncal_brier, 4),
            "p50_latency_ms": round(pt_uncal_p50, 3),
            "p95_latency_ms": round(pt_uncal_p95, 3),
        },
        {
            "model_variant": "PyTorch FP32 (Calibrated)",
            "temperature": round(temperature, 3),
            "accuracy": round(float(pt_cal_eval["accuracy"]), 4),
            "macro_f1": round(float(pt_cal_eval["macro_f1"]), 4),
            "ece": round(pt_cal_ece, 4),
            "brier_score": round(pt_cal_brier, 4),
            "p50_latency_ms": round(pt_cal_p50, 3),
            "p95_latency_ms": round(pt_cal_p95, 3),
        },
        {
            "model_variant": "ONNX FP32 (Calibrated)",
            "temperature": round(temperature, 3),
            "accuracy": round(float(onnx_fp32_eval["accuracy"]), 4),
            "macro_f1": round(float(onnx_fp32_eval["macro_f1"]), 4),
            "ece": round(onnx_fp32_ece, 4),
            "brier_score": round(onnx_fp32_brier, 4),
            "p50_latency_ms": round(onnx_fp32_p50, 3),
            "p95_latency_ms": round(onnx_fp32_p95, 3),
        },
        {
            "model_variant": quant_name,
            "temperature": round(temperature, 3),
            "accuracy": round(float(quant_eval["accuracy"]), 4),
            "macro_f1": round(float(quant_eval["macro_f1"]), 4),
            "ece": round(quant_ece, 4),
            "brier_score": round(quant_brier, 4),
            "p50_latency_ms": round(quant_p50, 3),
            "p95_latency_ms": round(quant_p95, 3),
        },
    ]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Dataset source: {bundle.source} | Learned T*: {temperature:.4f}")
    print(f"Saved ablation results to {output_csv}")
    for row in rows:
        print(row)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU inference & calibration.")
    parser.add_argument("--max-train-samples", type=int, default=8000)
    parser.add_argument("--max-test-samples", type=int, default=2000)
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--n-warmup", type=int, default=30)
    parser.add_argument("--n-runs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-synthetic", action="store_true")
    args = parser.parse_args()

    run_benchmark(
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
        max_features=args.max_features,
        epochs=args.epochs,
        n_warmup=args.n_warmup,
        n_runs=args.n_runs,
        seed=args.seed,
        force_synthetic=args.force_synthetic,
    )


if __name__ == "__main__":
    main()
