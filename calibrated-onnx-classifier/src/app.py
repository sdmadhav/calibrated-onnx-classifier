"""Streamlit interactive demo for calibrated ONNX headline classification."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import streamlit as st
import torch

# Ensure repository root is importable when launched via `streamlit run src/app.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration import (
    TemperatureScaler,
    compute_brier_score,
    compute_ece,
    softmax_numpy,
)
from src.data import load_and_prepare_data, vectorize_texts
from src.export_quantize import (
    OnnxInferenceSession,
    export_to_onnx,
    quantize_onnx_model,
)
from src.model_pytorch import evaluate_predictions, predict_logits, train_classifier

SAMPLE_HEADLINES = [
    "Central bank raises benchmark rate after stronger quarterly payroll report",
    "Semiconductor maker unveils 3nm neural accelerator for edge inference",
    "United FC wins dramatic overtime semifinal to clinch championship berth",
    "Diplomatic delegates sign bilateral maritime trade accord in Geneva",
]


@st.cache_resource(show_spinner="Training calibrated model and exporting ONNX...")
def load_demo_pipeline(max_train_samples: int = 4000, epochs: int = 6):
    """Train baseline MLP, fit TemperatureScaler, and prepare ONNX Runtime session."""
    bundle = load_and_prepare_data(
        max_train_samples=max_train_samples,
        max_test_samples=1000,
        max_features=4000,
        seed=42,
    )
    model, _ = train_classifier(
        bundle.X_train,
        bundle.y_train,
        bundle.X_cal,
        bundle.y_cal,
        epochs=epochs,
        seed=42,
    )

    cal_logits = predict_logits(model, bundle.X_cal)
    scaler = TemperatureScaler(base_model=model)
    cal_stats = scaler.fit(cal_logits, bundle.y_cal)
    optimal_temp = float(cal_stats["temperature"])

    test_logits = predict_logits(model, bundle.X_test)
    uncal_eval = evaluate_predictions(test_logits, bundle.y_test, temperature=1.0)
    cal_eval = evaluate_predictions(test_logits, bundle.y_test, temperature=optimal_temp)

    uncal_ece, uncal_bins = compute_ece(uncal_eval["probs"], bundle.y_test)
    cal_ece, cal_bins = compute_ece(cal_eval["probs"], bundle.y_test)
    uncal_brier = compute_brier_score(uncal_eval["probs"], bundle.y_test)
    cal_brier = compute_brier_score(cal_eval["probs"], bundle.y_test)

    artifact_dir = REPO_ROOT / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    onnx_fp32_path = export_to_onnx(
        model.eval(),
        input_dim=bundle.X_train.shape[1],
        onnx_path=artifact_dir / "app_raw_fp32.onnx",
    )
    onnx_int8_path = quantize_onnx_model(
        onnx_fp32_path,
        artifact_dir / "app_raw_int8.onnx",
    )

    return {
        "bundle": bundle,
        "model": model,
        "optimal_temp": optimal_temp,
        "test_logits": test_logits,
        "uncal_ece": uncal_ece,
        "cal_ece": cal_ece,
        "uncal_brier": uncal_brier,
        "cal_brier": cal_brier,
        "uncal_acc": float(uncal_eval["accuracy"]),
        "cal_acc": float(cal_eval["accuracy"]),
        "uncal_bins": uncal_bins,
        "cal_bins": cal_bins,
        "onnx_fp32_session": OnnxInferenceSession(onnx_fp32_path),
        "onnx_int8_session": (
            OnnxInferenceSession(onnx_int8_path)
            if onnx_int8_path is not None and onnx_int8_path.exists()
            else None
        ),
    }


def main() -> None:
    st.set_page_config(
        page_title="Calibrated ONNX News Classifier",
        layout="wide",
    )
    st.title("Calibrated ONNX News Classifier")
    st.caption(
        "Compare uncalibrated vs. temperature-scaled confidence, ECE, and CPU latency "
        "across PyTorch and ONNX Runtime."
    )

    with st.sidebar:
        st.header("Configuration")
        max_samples = st.select_slider(
            "Training Pool Size",
            options=[1500, 3000, 4000, 8000],
            value=4000,
        )
        epochs = st.slider("Training Epochs", min_value=3, max_value=12, value=6)
        pipeline = load_demo_pipeline(max_train_samples=max_samples, epochs=epochs)

        optimal_temp = pipeline["optimal_temp"]
        temperature = st.slider(
            "Temperature T (slider)",
            min_value=0.25,
            max_value=4.0,
            value=round(optimal_temp, 2),
            step=0.05,
            help=f"Optimal temperature learned on held-out calibration split: T* = {optimal_temp:.3f}",
        )
        backend_options = ["PyTorch FP32", "ONNX FP32"]
        if pipeline["onnx_int8_session"] is not None:
            backend_options.append("ONNX INT8")
        backend = st.selectbox("Inference Backend", backend_options, index=1)

    bundle = pipeline["bundle"]

    col_left, col_right = st.columns([1.15, 1.0], gap="large")

    with col_left:
        st.subheader("Headline Classification")
        preset = st.selectbox(
            "Load sample headline",
            ["Custom input..."] + SAMPLE_HEADLINES,
            index=1,
        )
        default_text = SAMPLE_HEADLINES[0] if preset == "Custom input..." else preset
        user_text = st.text_area("Enter news headline", value=default_text, height=90)

        if not user_text.strip():
            st.warning("Enter a non-empty headline to inspect class probabilities.")
        else:
            features = vectorize_texts(bundle.vectorizer, [user_text.strip()])

            t0 = time.perf_counter()
            if backend == "PyTorch FP32":
                with torch.no_grad():
                    logits = (
                        pipeline["model"](torch.as_tensor(features, dtype=torch.float32))
                        .cpu()
                        .numpy()
                    )
            elif backend == "ONNX FP32":
                logits = pipeline["onnx_fp32_session"].predict_logits(features)
            else:
                logits = pipeline["onnx_int8_session"].predict_logits(features)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            uncal_probs = softmax_numpy(logits, temperature=1.0)[0]
            cal_probs = softmax_numpy(logits, temperature=temperature)[0]
            pred_idx = int(np.argmax(cal_probs))
            pred_label = bundle.label_names[pred_idx]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Class", pred_label)
            m2.metric("Uncalibrated Conf", f"{uncal_probs[pred_idx] * 100:.1f}%")
            m3.metric(
                "Calibrated Conf",
                f"{cal_probs[pred_idx] * 100:.1f}%",
                delta=f"{(cal_probs[pred_idx] - uncal_probs[pred_idx]) * 100:+.1f}%",
            )
            m4.metric("Inference Latency", f"{latency_ms:.2f} ms")

            prob_df = pd.DataFrame(
                {
                    "Class": bundle.label_names,
                    "Uncalibrated (T=1.0)": np.round(uncal_probs, 4),
                    f"Calibrated (T={temperature:.2f})": np.round(cal_probs, 4),
                }
            ).set_index("Class")
            st.bar_chart(prob_df)

    with col_right:
        st.subheader("Calibration & Benchmark Overview")
        test_probs_slider = softmax_numpy(
            pipeline["test_logits"], temperature=temperature
        )
        slider_ece, slider_bins = compute_ece(test_probs_slider, bundle.y_test)
        slider_brier = compute_brier_score(test_probs_slider, bundle.y_test)

        k1, k2, k3 = st.columns(3)
        k1.metric("Test Accuracy", f"{pipeline['cal_acc'] * 100:.2f}%")
        k2.metric(
            "ECE (Slider vs T=1.0)",
            f"{slider_ece:.4f}",
            delta=f"{slider_ece - pipeline['uncal_ece']:+.4f}",
            delta_color="inverse",
        )
        k3.metric(
            "Brier Score",
            f"{slider_brier:.4f}",
            delta=f"{slider_brier - pipeline['uncal_brier']:+.4f}",
            delta_color="inverse",
        )

        rel_rows = [
            {
                "Bin": f"{b['bin_lower']:.2f}-{b['bin_upper']:.2f}",
                "Avg Confidence": round(float(b["avg_confidence"]), 3),
                "Empirical Accuracy": round(float(b["accuracy"]), 3),
                "Count": int(b["count"]),
            }
            for b in slider_bins
            if int(b["count"]) > 0
        ]
        st.caption(
            f"Reliability breakdown (T={temperature:.2f}, optimal T*={optimal_temp:.3f}, "
            f"source={bundle.source})"
        )
        st.dataframe(pd.DataFrame(rel_rows), use_container_width=True, hide_index=True)

        ablation_path = REPO_ROOT / "eval" / "ablation_table.csv"
        if ablation_path.exists():
            st.subheader("CPU Ablation Table")
            st.dataframe(
                pd.read_csv(ablation_path),
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
