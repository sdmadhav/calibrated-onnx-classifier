import initPy from '../calibrated-onnx-classifier/src/__init__.py?raw';
import dataPy from '../calibrated-onnx-classifier/src/data.py?raw';
import modelPy from '../calibrated-onnx-classifier/src/model_pytorch.py?raw';
import calibrationPy from '../calibrated-onnx-classifier/src/calibration.py?raw';
import exportQuantizePy from '../calibrated-onnx-classifier/src/export_quantize.py?raw';
import apiPy from '../calibrated-onnx-classifier/src/api.py?raw';
import appPy from '../calibrated-onnx-classifier/src/app.py?raw';
import testCalibrationPy from '../calibrated-onnx-classifier/tests/test_calibration.py?raw';
import testOnnxParityPy from '../calibrated-onnx-classifier/tests/test_onnx_parity.py?raw';
import testApiPy from '../calibrated-onnx-classifier/tests/test_api.py?raw';
import benchmarkCpuPy from '../calibrated-onnx-classifier/eval/benchmark_cpu.py?raw';
import ablationCsv from '../calibrated-onnx-classifier/eval/ablation_table.csv?raw';
import dockerfileText from '../calibrated-onnx-classifier/Dockerfile?raw';
import requirementsText from '../calibrated-onnx-classifier/requirements.txt?raw';
import readmeMd from '../calibrated-onnx-classifier/README.md?raw';

export interface RepoFile {
  path: string;
  folder: 'src' | 'tests' | 'eval' | 'root';
  stage: 'Basic' | 'Intermediate' | 'Advanced';
  summary: string;
  content: string;
}

export const REPO_FILES: RepoFile[] = [
  {
    path: 'src/__init__.py',
    folder: 'src',
    stage: 'Basic',
    summary: 'Package version and AG News class label definitions.',
    content: initPy,
  },
  {
    path: 'src/data.py',
    folder: 'src',
    stage: 'Basic',
    summary: 'AG News loader with deterministic synthetic fallback, stratified split, and train-only TF-IDF.',
    content: dataPy,
  },
  {
    path: 'src/model_pytorch.py',
    folder: 'src',
    stage: 'Basic',
    summary: 'NewsClassifierMLP with LayerNorm, AdamW training loop, and macro-F1 evaluation.',
    content: modelPy,
  },
  {
    path: 'src/calibration.py',
    folder: 'src',
    stage: 'Intermediate',
    summary: 'NumPy ECE, Brier score, and log-parameterized PyTorch TemperatureScaler.',
    content: calibrationPy,
  },
  {
    path: 'src/export_quantize.py',
    folder: 'src',
    stage: 'Intermediate',
    summary: 'Dynamic-batch ONNX export, INT8 dynamic quantization, and CPU inference wrappers.',
    content: exportQuantizePy,
  },
  {
    path: 'src/api.py',
    folder: 'src',
    stage: 'Advanced',
    summary: 'FastAPI /health and /predict endpoints with Pydantic schemas and empty-input safety.',
    content: apiPy,
  },
  {
    path: 'src/app.py',
    folder: 'src',
    stage: 'Advanced',
    summary: 'Interactive Streamlit app for confidence calibration and latency/ECE inspection.',
    content: appPy,
  },
  {
    path: 'tests/test_calibration.py',
    folder: 'tests',
    stage: 'Intermediate',
    summary: 'Unit tests for ECE, Brier score formula, argmax invariance, and NLL reduction.',
    content: testCalibrationPy,
  },
  {
    path: 'tests/test_onnx_parity.py',
    folder: 'tests',
    stage: 'Intermediate',
    summary: 'Dynamic-batch PyTorch vs. ONNX FP32 numerical parity and INT8 agreement tests.',
    content: testOnnxParityPy,
  },
  {
    path: 'tests/test_api.py',
    folder: 'tests',
    stage: 'Advanced',
    summary: 'FastAPI TestClient tests covering /health, /predict, and whitespace edge cases.',
    content: testApiPy,
  },
  {
    path: 'eval/benchmark_cpu.py',
    folder: 'eval',
    stage: 'Advanced',
    summary: 'End-to-end CPU benchmark generating p50/p95 latency and calibration metrics.',
    content: benchmarkCpuPy,
  },
  {
    path: 'eval/ablation_table.csv',
    folder: 'eval',
    stage: 'Advanced',
    summary: 'Ablation results across PyTorch FP32, Calibrated PyTorch, ONNX FP32, and INT8.',
    content: ablationCsv,
  },
  {
    path: 'Dockerfile',
    folder: 'root',
    stage: 'Advanced',
    summary: 'Non-root Python 3.11-slim container running Uvicorn on port 8000.',
    content: dockerfileText,
  },
  {
    path: 'requirements.txt',
    folder: 'root',
    stage: 'Basic',
    summary: 'Reproducible dependency constraints for local laptop or Google Colab.',
    content: requirementsText,
  },
  {
    path: 'README.md',
    folder: 'root',
    stage: 'Advanced',
    summary: 'Build ladder walkthrough, benchmark table, and quickstart commands.',
    content: readmeMd,
  },
];

export interface AblationRow {
  model_variant: string;
  temperature: number;
  accuracy: number;
  macro_f1: number;
  ece: number;
  brier_score: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
}

export function parseAblationCsv(csvText: string): AblationRow[] {
  const lines = csvText.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  return lines.slice(1).map((line) => {
    const [
      model_variant,
      temperature,
      accuracy,
      macro_f1,
      ece,
      brier_score,
      p50_latency_ms,
      p95_latency_ms,
    ] = line.split(',');
    return {
      model_variant,
      temperature: Number(temperature),
      accuracy: Number(accuracy),
      macro_f1: Number(macro_f1),
      ece: Number(ece),
      brier_score: Number(brier_score),
      p50_latency_ms: Number(p50_latency_ms),
      p95_latency_ms: Number(p95_latency_ms),
    };
  });
}
