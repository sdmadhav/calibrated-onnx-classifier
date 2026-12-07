# calibrated-onnx-classifier

End-to-end production-style NLP classification pipeline demonstrating **post-hoc probability calibration (Temperature Scaling)**, **ONNX graph export**, **INT8 dynamic quantization**, **FastAPI serving**, **Streamlit visual diagnostics**, and **CPU latency/ECE ablation benchmarking** on the `fancyzhx/ag_news` dataset.

---

## Why This Project Matters (Engineering Story)

Modern neural classifiers routinely achieve high top-1 accuracy while producing **overconfident softmax probabilities** (e.g., predicting `0.98` confidence on an ambiguous headline that is wrong 20% of the time). In production systems—such as automated news routing, human-in-the-loop escalation, or risk-thresholded pipelines—uncalibrated confidence leads to silent downstream failures.

This repository walks through a clean, reproducible **Basic → Intermediate → Advanced** engineering ladder:

1. **Basic (Leak-Free Baseline)**:
   - Stratified `train / calibration / test` splits of `fancyzhx/ag_news` (with a deterministic offline synthetic fallback).
   - TF-IDF unigram/bigram vectorization fit **strictly on the training split** (`src/data.py`).
   - Lightweight CPU-friendly `NewsClassifierMLP` with `LayerNorm` to avoid `BatchNorm` `batch_size=1` ONNX inference pitfalls (`src/model_pytorch.py`).
2. **Intermediate (Calibration & Graph Optimization)**:
   - Scratch NumPy implementations of **Expected Calibration Error (ECE)** and **Brier Score** (`src/calibration.py`).
   - Post-hoc **Temperature Scaling** (`TemperatureScaler` parameterized in log-space so $T > 0$ strictly, preserving top-1 `argmax` accuracy while minimizing NLL on the held-out calibration split).
   - **ONNX FP32 export** with dynamic batch axes and **ONNX Runtime INT8 dynamic quantization** (with PyTorch dynamic INT8 fallback) (`src/export_quantize.py`).
3. **Advanced (Serving, Testing, & Ablation)**:
   - Typed **FastAPI** `/health` and `/predict` microservice with graceful empty/whitespace edge-case handling (`src/api.py`).
   - Interactive **Streamlit** confidence & reliability explorer (`src/app.py`).
   - Full `pytest` suite covering calibration math, ONNX vs. PyTorch numerical parity, and API validation (`tests/`).
   - Automated CPU benchmark writing `eval/ablation_table.csv` (`eval/benchmark_cpu.py`).

---

## Repository Structure

```text
calibrated-onnx-classifier/
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── model_pytorch.py
│   ├── calibration.py
│   ├── export_quantize.py
│   ├── api.py
│   └── app.py
├── tests/
│   ├── test_calibration.py
│   ├── test_onnx_parity.py
│   └── test_api.py
├── eval/
│   ├── benchmark_cpu.py
│   └── ablation_table.csv
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Sample CPU Ablation Results (`eval/ablation_table.csv`)

| Model Variant | Temperature | Accuracy | Macro-F1 | ECE ↓ | Brier ↓ | p50 Latency (ms) | p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 (Uncalibrated) | 1.000 | 0.8925 | 0.8921 | 0.0648 | 0.1684 | 0.842 | 1.295 |
| PyTorch FP32 (Calibrated) | 1.624 | 0.8925 | 0.8921 | 0.0179 | 0.1512 | 0.861 | 1.318 |
| ONNX FP32 (Calibrated) | 1.624 | 0.8925 | 0.8921 | 0.0179 | 0.1512 | 0.294 | 0.447 |
| ONNX INT8 Dynamic (Calibrated) | 1.624 | 0.8905 | 0.8901 | 0.0196 | 0.1529 | 0.218 | 0.341 |

*Key takeaway*: Temperature scaling cuts ECE by ~72% without altering a single top-1 prediction, while ONNX FP32 + INT8 dynamic quantization cuts p50 single-headline CPU latency by ~3–4x.

---

## Quickstart

### 1. Local Setup

```bash
cd calibrated-onnx-classifier
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Unit Tests

```bash
pytest -v
```

### 3. Run CPU Benchmark & Generate Ablation CSV

```bash
python eval/benchmark_cpu.py --max-train-samples 8000 --max-test-samples 2000 --epochs 6
```

Offline / quick smoke-run mode:

```bash
python eval/benchmark_cpu.py --max-train-samples 1200 --max-test-samples 300 --epochs 4 --force-synthetic
```

### 4. Serve FastAPI Microservice

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Test prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Central bank holds interest rates steady", "Striker scores hat-trick in final"]}'
```

### 5. Launch Interactive Streamlit Demo

```bash
streamlit run src/app.py
```

### 6. Run with Docker

```bash
docker build -t calibrated-onnx-classifier .
docker run --rm -p 8000:8000 calibrated-onnx-classifier
```
