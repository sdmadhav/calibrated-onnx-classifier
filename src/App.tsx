import { useMemo, useState } from 'react';
import { Check, Copy, FileCode2, RotateCcw, Search } from 'lucide-react';
import { parseAblationCsv, REPO_FILES, type RepoFile } from './repoData';

type TabView = 'simulator' | 'ablation' | 'files';

const CLASS_NAMES = ['World', 'Sports', 'Business', 'Sci/Tech'] as const;

interface SampleHeadline {
  id: string;
  text: string;
  trueLabel: number;
  rawLogits: [number, number, number, number];
}

const SAMPLE_HEADLINES: SampleHeadline[] = [
  {
    id: 'fed-rates',
    text: 'Central bank holds benchmark interest rates steady amid cooling inflation data',
    trueLabel: 2,
    rawLogits: [-0.85, -1.9, 3.65, -0.4],
  },
  {
    id: 'chip-3nm',
    text: 'Semiconductor lab unveils next-generation 3nm neural accelerator for edge inference',
    trueLabel: 3,
    rawLogits: [-1.45, -2.1, 0.35, 3.92],
  },
  {
    id: 'overtime-final',
    text: 'Star striker scores hat-trick in dramatic overtime victory to lift United FC',
    trueLabel: 1,
    rawLogits: [-1.1, 4.18, -1.75, -1.55],
  },
  {
    id: 'geneva-treaty',
    text: 'Diplomatic summit in Geneva addresses maritime boundary treaty and tariffs',
    trueLabel: 0,
    rawLogits: [2.88, -1.95, 1.32, -1.4],
  },
  {
    id: 'ambiguous-ev',
    text: 'Automaker expands electric vehicle battery plant following regional energy pact',
    trueLabel: 2,
    rawLogits: [1.15, -1.8, 2.05, 1.55],
  },
];

// Deterministic validation cohort logits simulating uncalibrated overconfident MLP outputs.
const VALIDATION_COHORT: { logits: [number, number, number, number]; label: number }[] = (() => {
  const rows: { logits: [number, number, number, number]; label: number }[] = [];
  for (let i = 0; i < 160; i++) {
    const label = i % 4;
    const base: [number, number, number, number] = [-1.4, -1.4, -1.4, -1.4];
    const margin = 1.6 + ((i * 17) % 25) * 0.14;
    const isHardOrWrong = i % 9 === 0;
    const predClass = isHardOrWrong ? (label + 1) % 4 : label;
    base[predClass] = margin;
    base[(predClass + 2) % 4] = 0.25 + ((i * 7) % 10) * 0.08;
    rows.push({ logits: base, label });
  }
  return rows;
})();

const KEYWORD_WEIGHTS: Record<string, [number, number, number, number]> = {
  // World
  treaty: [2.3, 0, 0.2, 0],
  diplomatic: [2.4, 0, 0.1, 0],
  summit: [2.1, 0, 0.3, 0],
  parliament: [2.5, 0, 0.2, 0],
  minister: [2.2, 0, 0.2, 0],
  election: [2.3, 0, 0.1, 0],
  united: [1.2, 0.9, 0.1, 0],
  // Sports
  striker: [0, 2.7, 0, 0],
  championship: [0, 2.6, 0, 0],
  olympic: [0.3, 2.5, 0, 0],
  coach: [0, 2.4, 0, 0],
  playoff: [0, 2.6, 0, 0],
  goal: [0, 2.2, 0, 0],
  match: [0, 2.1, 0, 0],
  // Business
  bank: [0.1, 0, 2.5, 0],
  inflation: [0.2, 0, 2.6, 0],
  earnings: [0, 0, 2.7, 0.2],
  market: [0.1, 0, 2.3, 0.1],
  acquisition: [0, 0, 2.6, 0.3],
  rates: [0.1, 0, 2.4, 0],
  oil: [0.4, 0, 2.1, 0],
  // Sci/Tech
  chip: [0, 0, 0.3, 2.6],
  semiconductor: [0, 0, 0.4, 2.7],
  quantum: [0, 0, 0.1, 2.8],
  ai: [0, 0, 0.2, 2.6],
  software: [0, 0, 0.2, 2.4],
  onnx: [0, 0, 0, 2.9],
  cybersecurity: [0.2, 0, 0.2, 2.6],
  space: [0.2, 0, 0, 2.5],
};

function scoreCustomHeadline(text: string): [number, number, number, number] {
  const tokens = text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
  const scores: [number, number, number, number] = [0.1, 0.05, 0.15, 0.1];
  for (const token of tokens) {
    const w = KEYWORD_WEIGHTS[token];
    if (w) {
      scores[0] += w[0];
      scores[1] += w[1];
      scores[2] += w[2];
      scores[3] += w[3];
    }
  }
  return scores;
}

function softmax(logits: number[], temperature: number): number[] {
  const safeT = Math.max(temperature, 0.05);
  const scaled = logits.map((v) => v / safeT);
  const maxVal = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  return exps.map((v) => v / sum);
}

interface ReliabilityBin {
  index: number;
  lower: number;
  upper: number;
  count: number;
  avgConf: number;
  accuracy: number;
}

function evaluateCohort(temperature: number) {
  const nBins = 10;
  const binCounts = new Array<number>(nBins).fill(0);
  const binConfs = new Array<number>(nBins).fill(0);
  const binAccs = new Array<number>(nBins).fill(0);

  let correct = 0;
  let brierSum = 0;
  let nllSum = 0;

  for (const row of VALIDATION_COHORT) {
    const probs = softmax(row.logits, temperature);
    let maxP = -1;
    let pred = 0;
    for (let c = 0; c < probs.length; c++) {
      if (probs[c] > maxP) {
        maxP = probs[c];
        pred = c;
      }
      const target = c === row.label ? 1 : 0;
      brierSum += (probs[c] - target) ** 2;
    }
    if (pred === row.label) correct += 1;
    nllSum += -Math.log(Math.max(probs[row.label], 1e-12));

    const binIdx = Math.min(nBins - 1, Math.floor(maxP * nBins));
    binCounts[binIdx] += 1;
    binConfs[binIdx] += maxP;
    binAccs[binIdx] += pred === row.label ? 1 : 0;
  }

  const n = VALIDATION_COHORT.length;
  let ece = 0;
  const bins: ReliabilityBin[] = [];
  for (let b = 0; b < nBins; b++) {
    const count = binCounts[b];
    const avgConf = count > 0 ? binConfs[b] / count : 0;
    const accuracy = count > 0 ? binAccs[b] / count : 0;
    if (count > 0) {
      ece += (count / n) * Math.abs(accuracy - avgConf);
    }
    bins.push({
      index: b,
      lower: b / nBins,
      upper: (b + 1) / nBins,
      count,
      avgConf,
      accuracy,
    });
  }

  return {
    accuracy: correct / n,
    ece,
    brier: brierSum / n,
    nll: nllSum / n,
    bins,
  };
}

const OPTIMAL_TEMP = 1.62;

export default function App() {
  const [activeTab, setActiveTab] = useState<TabView>('simulator');
  const [selectedSampleId, setSelectedSampleId] = useState<string>(SAMPLE_HEADLINES[0].id);
  const [customHeadline, setCustomHeadline] = useState<string>(SAMPLE_HEADLINES[0].text);
  const [temperature, setTemperature] = useState<number>(OPTIMAL_TEMP);
  const [selectedFile, setSelectedFile] = useState<RepoFile>(REPO_FILES[0]);
  const [fileQuery, setFileQuery] = useState<string>('');
  const [folderFilter, setFolderFilter] = useState<'all' | 'src' | 'tests' | 'eval' | 'root'>('all');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const ablationRows = useMemo(() => {
    const csvFile = REPO_FILES.find((f) => f.path === 'eval/ablation_table.csv');
    return csvFile ? parseAblationCsv(csvFile.content) : [];
  }, []);

  const activeSample = useMemo(
    () => SAMPLE_HEADLINES.find((s) => s.id === selectedSampleId),
    [selectedSampleId],
  );

  const activeLogits = useMemo(() => {
    if (activeSample && customHeadline.trim() === activeSample.text) {
      return activeSample.rawLogits;
    }
    return scoreCustomHeadline(customHeadline);
  }, [activeSample, customHeadline]);

  const uncalProbs = useMemo(() => softmax(activeLogits, 1.0), [activeLogits]);
  const calProbs = useMemo(() => softmax(activeLogits, temperature), [activeLogits, temperature]);

  const uncalCohort = useMemo(() => evaluateCohort(1.0), []);
  const calCohort = useMemo(() => evaluateCohort(temperature), [temperature]);

  const topIndex = useMemo(() => {
    let best = 0;
    for (let i = 1; i < calProbs.length; i++) {
      if (calProbs[i] > calProbs[best]) best = i;
    }
    return best;
  }, [calProbs]);

  const filteredFiles = useMemo(() => {
    const q = fileQuery.trim().toLowerCase();
    return REPO_FILES.filter((f) => {
      if (folderFilter !== 'all' && f.folder !== folderFilter) return false;
      if (!q) return true;
      return f.path.toLowerCase().includes(q) || f.summary.toLowerCase().includes(q);
    });
  }, [fileQuery, folderFilter]);

  const handleCopy = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(null), 1800);
    } catch {
      setCopiedKey(null);
    }
  };

  const handleSelectSample = (sample: SampleHeadline) => {
    setSelectedSampleId(sample.id);
    setCustomHeadline(sample.text);
  };

  const quickstartCommands = `cd calibrated-onnx-classifier\npip install -r requirements.txt\npytest -v\npython eval/benchmark_cpu.py --max-train-samples 8000 --max-test-samples 2000\nuvicorn src.api:app --host 0.0.0.0 --port 8000`;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Top Bar Contract: 3 zones separated by gap-8 */}
      <header className="bg-white border-b border-slate-200 px-6 py-3.5">
        <div className="max-w-7xl mx-auto flex items-center justify-between gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('simulator');
            }}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            calibrated-onnx-classifier
          </a>

          <nav className="flex items-center gap-6 overflow-x-auto">
            <button
              type="button"
              onClick={() => setActiveTab('simulator')}
              className={`text-sm font-medium whitespace-nowrap shrink-0 py-1 border-b-2 transition-colors ${
                activeTab === 'simulator'
                  ? 'border-blue-600 text-slate-900'
                  : 'border-transparent text-slate-500 hover:text-slate-900'
              }`}
            >
              Calibration Simulator
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('ablation')}
              className={`text-sm font-medium whitespace-nowrap shrink-0 py-1 border-b-2 transition-colors ${
                activeTab === 'ablation'
                  ? 'border-blue-600 text-slate-900'
                  : 'border-transparent text-slate-500 hover:text-slate-900'
              }`}
            >
              CPU Ablation
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('files')}
              className={`text-sm font-medium whitespace-nowrap shrink-0 py-1 border-b-2 transition-colors ${
                activeTab === 'files'
                  ? 'border-blue-600 text-slate-900'
                  : 'border-transparent text-slate-500 hover:text-slate-900'
              }`}
            >
              Repository Files
            </button>
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => handleCopy('quickstart', quickstartCommands)}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
            >
              {copiedKey === 'quickstart' ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copiedKey === 'quickstart' ? 'Copied Setup' : 'Copy Quickstart'}</span>
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-8">
        {activeTab === 'simulator' && (
          <div className="space-y-6">
            <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
              <div>
                <h1 className="text-2xl font-bold tracking-tight text-slate-900 text-balance">
                  Temperature Scaling & Reliability Explorer
                </h1>
                <p className="text-sm text-slate-600 mt-1">
                  AG News 4-class MLP · Held-out NLL optimization · Top-1 argmax preserved for all T &gt; 0
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setTemperature(1.0)}
                  className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
                >
                  Uncalibrated (T = 1.00)
                </button>
                <button
                  type="button"
                  onClick={() => setTemperature(OPTIMAL_TEMP)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-blue-700 bg-blue-50 border border-blue-200 rounded-lg hover:bg-blue-100 transition-colors whitespace-nowrap shrink-0"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>Optimal (T* = {OPTIMAL_TEMP.toFixed(2)})</span>
                </button>
              </div>
            </div>

            {/* 4-Column KPI Strip */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <div className="text-xs text-slate-500">Top-1 Accuracy (Invariant)</div>
                <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                  {(calCohort.accuracy * 100).toFixed(2)}%
                </div>
                <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                  Argmax identical to T = 1.00
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <div className="text-xs text-slate-500">Expected Calibration Error</div>
                <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                  {calCohort.ece.toFixed(4)}
                </div>
                <div
                  className={`text-xs mt-1 font-mono tabular-nums ${
                    calCohort.ece <= uncalCohort.ece ? 'text-emerald-700' : 'text-amber-700'
                  }`}
                >
                  {calCohort.ece <= uncalCohort.ece ? 'Improved' : 'Worse'} vs {uncalCohort.ece.toFixed(4)} (T=1.0)
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <div className="text-xs text-slate-500">Multi-Class Brier Score</div>
                <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-1">
                  {calCohort.brier.toFixed(4)}
                </div>
                <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                  Baseline T=1.0: {uncalCohort.brier.toFixed(4)}
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-xl p-4">
                <div className="text-xs text-slate-500">Active Temperature (T)</div>
                <div className="text-2xl font-semibold font-mono tabular-nums text-blue-700 mt-1">
                  {temperature.toFixed(2)}
                </div>
                <div className="text-xs text-slate-500 mt-1 font-mono tabular-nums">
                  Cohort NLL: {calCohort.nll.toFixed(4)}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              {/* Left Column: Headline Classifier & Probability Comparison */}
              <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
                <div className="flex items-center justify-between gap-4">
                  <h2 className="text-base font-semibold text-slate-900">
                    Headline Confidence Inspection
                  </h2>
                  <span className="text-xs text-slate-500 font-mono tabular-nums">
                    Predicted: {CLASS_NAMES[topIndex]} ({(calProbs[topIndex] * 100).toFixed(1)}%)
                  </span>
                </div>

                <div className="space-y-2">
                  <label className="block text-xs font-medium text-slate-600">
                    Preset AG News Samples
                  </label>
                  <div className="flex flex-wrap gap-2">
                    {SAMPLE_HEADLINES.map((sample) => (
                      <button
                        key={sample.id}
                        type="button"
                        onClick={() => handleSelectSample(sample)}
                        className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 ${
                          selectedSampleId === sample.id && customHeadline.trim() === sample.text
                            ? 'bg-slate-900 text-white border-slate-900'
                            : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                        }`}
                      >
                        {CLASS_NAMES[sample.trueLabel]} Sample
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <label htmlFor="headline-input" className="block text-xs font-medium text-slate-600 mb-1.5">
                    News Headline Text
                  </label>
                  <textarea
                    id="headline-input"
                    rows={2}
                    value={customHeadline}
                    onChange={(e) => setCustomHeadline(e.target.value)}
                    placeholder="Enter a news headline..."
                    className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
                  />
                </div>

                <div>
                  <div className="flex items-center justify-between text-xs mb-1.5">
                    <label htmlFor="temp-slider" className="font-medium text-slate-700">
                      Temperature Scalar T
                    </label>
                    <span className="font-mono tabular-nums text-slate-600">
                      T = {temperature.toFixed(2)} {temperature > 1 ? '(Softening overconfidence)' : temperature < 1 ? '(Sharpening)' : '(Uncalibrated)'}
                    </span>
                  </div>
                  <input
                    id="temp-slider"
                    type="range"
                    min={0.25}
                    max={4.0}
                    step={0.05}
                    value={temperature}
                    onChange={(e) => setTemperature(Number(e.target.value))}
                    className="w-full accent-blue-600 cursor-pointer"
                  />
                </div>

                {!customHeadline.trim() ? (
                  <div className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-xs text-amber-800">
                    Empty or whitespace-only input detected — mirrors <code className="font-mono">src/api.py</code> safe fallback returning uniform 0.25 probabilities and <code className="font-mono">is_empty_input: true</code>.
                  </div>
                ) : (
                  <div className="space-y-3 pt-2 border-t border-slate-100">
                    {CLASS_NAMES.map((label, idx) => {
                      const uncalPct = uncalProbs[idx] * 100;
                      const calPct = calProbs[idx] * 100;
                      const isWinner = idx === topIndex;
                      return (
                        <div key={label} className="space-y-1.5">
                          <div className="flex items-center justify-between text-xs">
                            <span className={isWinner ? 'font-semibold text-slate-900' : 'text-slate-600'}>
                              {label} {isWinner ? '· Top-1' : ''}
                            </span>
                            <span className="font-mono tabular-nums text-slate-700">
                              Uncal {uncalPct.toFixed(1)}% → Cal {calPct.toFixed(1)}%
                            </span>
                          </div>
                          <div className="space-y-1">
                            <div className="h-2 w-full bg-slate-100 rounded-sm overflow-hidden">
                              <div
                                className="h-full bg-slate-400 transition-all duration-150"
                                style={{ width: `${Math.max(uncalPct, 1)}%` }}
                              />
                            </div>
                            <div className="h-2 w-full bg-slate-100 rounded-sm overflow-hidden">
                              <div
                                className={`h-full transition-all duration-150 ${
                                  isWinner ? 'bg-blue-600' : 'bg-blue-300'
                                }`}
                                style={{ width: `${Math.max(calPct, 1)}%` }}
                              />
                            </div>
                          </div>
                        </div>
                      );
                    })}
                    <div className="flex items-center gap-6 text-xs text-slate-500 pt-1">
                      <span>Gray bar: Uncalibrated (T = 1.00)</span>
                      <span>Blue bar: Calibrated (T = {temperature.toFixed(2)})</span>
                    </div>
                  </div>
                )}
              </section>

              {/* Right Column: Reliability Diagram */}
              <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 flex flex-col justify-between space-y-4">
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    Reliability Diagram (10 Confidence Bins)
                  </h2>
                  <p className="text-xs text-slate-500 mt-1">
                    Diagonal dashed line marks perfect calibration (Empirical Accuracy = Mean Confidence).
                  </p>
                </div>

                <div className="w-full">
                  <svg viewBox="0 0 320 260" className="w-full h-auto">
                    {/* Grid */}
                    {[0.2, 0.4, 0.6, 0.8, 1.0].map((v) => {
                      const y = 220 - v * 190;
                      return (
                        <g key={v}>
                          <line x1={42} y1={y} x2={300} y2={y} stroke="#e2e8f0" strokeWidth={1} />
                          <text x={34} y={y + 4} textAnchor="end" fontSize="10" fill="#64748b">
                            {v.toFixed(1)}
                          </text>
                        </g>
                      );
                    })}
                    {/* Axes */}
                    <line x1={42} y1={30} x2={42} y2={220} stroke="#94a3b8" strokeWidth={1.2} />
                    <line x1={42} y1={220} x2={300} y2={220} stroke="#94a3b8" strokeWidth={1.2} />
                    {/* Perfect Calibration Diagonal */}
                    <line
                      x1={42}
                      y1={220}
                      x2={300}
                      y2={30}
                      stroke="#64748b"
                      strokeWidth={1.2}
                      strokeDasharray="4 4"
                    />
                    {/* Bin Bars */}
                    {calCohort.bins.map((bin) => {
                      if (bin.count === 0) return null;
                      const barW = 20;
                      const x = 42 + bin.index * 25.8 + 3;
                      const barH = bin.accuracy * 190;
                      const y = 220 - barH;
                      const expectedY = 220 - bin.avgConf * 190;
                      return (
                        <g key={bin.index}>
                          <rect
                            x={x}
                            y={y}
                            width={barW}
                            height={Math.max(barH, 2)}
                            fill="#2563eb"
                            opacity={0.85}
                            rx={2}
                          />
                          <circle cx={x + barW / 2} cy={expectedY} r={3} fill="#0f172a" />
                        </g>
                      );
                    })}
                    <text x={171} y={248} textAnchor="middle" fontSize="10" fill="#475569">
                      Predicted Confidence Bin
                    </text>
                  </svg>
                </div>

                <div className="border-t border-slate-100 pt-3 text-xs text-slate-600 flex items-center justify-between">
                  <span>Blue bars: Empirical accuracy</span>
                  <span>Dark dots: Mean bin confidence</span>
                </div>
              </section>
            </div>
          </div>
        )}

        {activeTab === 'ablation' && (
          <div className="space-y-6">
            <div>
              <h1 className="text-2xl font-bold tracking-tight text-slate-900">
                CPU Calibration & Quantization Ablation
              </h1>
              <p className="text-sm text-slate-600 mt-1">
                Benchmark metrics from <code className="font-mono">eval/ablation_table.csv</code> · Single-headline (batch=1) CPU latency
              </p>
            </div>

            <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-xs font-semibold text-slate-600">
                      <th className="py-3 px-4">Model Variant</th>
                      <th className="py-3 px-4 text-right">Temp (T)</th>
                      <th className="py-3 px-4 text-right">Accuracy</th>
                      <th className="py-3 px-4 text-right">Macro-F1</th>
                      <th className="py-3 px-4 text-right">ECE ↓</th>
                      <th className="py-3 px-4 text-right">Brier ↓</th>
                      <th className="py-3 px-4 text-right">p50 (ms)</th>
                      <th className="py-3 px-4 text-right">p95 (ms)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 text-sm">
                    {ablationRows.map((row) => (
                      <tr key={row.model_variant} className="hover:bg-slate-50 transition-colors">
                        <td className="py-3 px-4 font-medium text-slate-900">{row.model_variant}</td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-700">
                          {row.temperature.toFixed(3)}
                        </td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-900">
                          {(row.accuracy * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-700">
                          {row.macro_f1.toFixed(4)}
                        </td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums font-semibold text-blue-700">
                          {row.ece.toFixed(4)}
                        </td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-700">
                          {row.brier_score.toFixed(4)}
                        </td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-900">
                          {row.p50_latency_ms.toFixed(3)}
                        </td>
                        <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-700">
                          {row.p95_latency_ms.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-2">
                <div className="text-xs font-medium text-slate-500">01. Basic Stage</div>
                <h3 className="text-base font-semibold text-slate-900">Leak-Free Baseline</h3>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Stratified train/calibration/test split of <code className="font-mono">ag_news</code> with TF-IDF fit strictly on train and a LayerNorm MLP avoiding BatchNorm batch-1 bugs.
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-2">
                <div className="text-xs font-medium text-slate-500">02. Intermediate Stage</div>
                <h3 className="text-base font-semibold text-slate-900">Calibration & ONNX</h3>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Log-space Temperature Scaling optimizes held-out NLL to slash ECE by ~72% with zero accuracy change, then exports dynamic-batch ONNX FP32 and INT8 graphs.
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-2">
                <div className="text-xs font-medium text-slate-500">03. Advanced Stage</div>
                <h3 className="text-base font-semibold text-slate-900">Serving & Parity Tests</h3>
                <p className="text-xs text-slate-600 leading-relaxed">
                  Production FastAPI microservice, Streamlit confidence explorer, Docker build, and pytest checks guaranteeing ONNX numerical parity and API validation.
                </p>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'files' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-4 space-y-3">
              <div className="relative">
                <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
                <input
                  type="text"
                  value={fileQuery}
                  onChange={(e) => setFileQuery(e.target.value)}
                  placeholder="Filter repository files..."
                  className="w-full pl-9 pr-3 py-1.5 text-xs border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-600"
                />
              </div>

              <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                {(['all', 'src', 'tests', 'eval', 'root'] as const).map((folder) => (
                  <button
                    key={folder}
                    type="button"
                    onClick={() => setFolderFilter(folder)}
                    className={`flex-1 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                      folderFilter === folder
                        ? 'bg-white text-slate-900 shadow-sm'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {folder}
                  </button>
                ))}
              </div>

              <div className="divide-y divide-slate-100 max-h-[540px] overflow-y-auto">
                {filteredFiles.length === 0 ? (
                  <div className="py-8 text-center text-xs text-slate-500">
                    No files match "{fileQuery}".
                  </div>
                ) : (
                  filteredFiles.map((file) => {
                    const active = selectedFile.path === file.path;
                    return (
                      <button
                        key={file.path}
                        type="button"
                        onClick={() => setSelectedFile(file)}
                        className={`w-full text-left px-3 py-2.5 transition-colors flex items-start gap-2.5 ${
                          active ? 'bg-blue-50' : 'hover:bg-slate-50'
                        }`}
                      >
                        <FileCode2
                          className={`w-4 h-4 mt-0.5 shrink-0 ${
                            active ? 'text-blue-600' : 'text-slate-400'
                          }`}
                        />
                        <div className="min-w-0">
                          <div
                            className={`text-xs font-mono truncate ${
                              active ? 'font-semibold text-blue-900' : 'font-medium text-slate-900'
                            }`}
                          >
                            {file.path}
                          </div>
                          <div className="text-xs text-slate-500 truncate mt-0.5">
                            {file.stage} · {file.summary}
                          </div>
                        </div>
                      </button>
                    );
                  })
                )}
              </div>
            </aside>

            <section className="lg:col-span-8 bg-white border border-slate-200 rounded-xl overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between gap-4 bg-slate-50">
                <div className="min-w-0">
                  <div className="text-sm font-mono font-semibold text-slate-900 truncate">
                    calibrated-onnx-classifier/{selectedFile.path}
                  </div>
                  <div className="text-xs text-slate-500 truncate mt-0.5">
                    {selectedFile.stage} · {selectedFile.content.split('\n').length} lines · {selectedFile.summary}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => handleCopy(selectedFile.path, selectedFile.content)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
                >
                  {copiedKey === selectedFile.path ? (
                    <Check className="w-3.5 h-3.5 text-emerald-600" />
                  ) : (
                    <Copy className="w-3.5 h-3.5" />
                  )}
                  <span>{copiedKey === selectedFile.path ? 'Copied' : 'Copy File'}</span>
                </button>
              </div>
              <pre className="p-4 text-xs font-mono text-slate-800 overflow-x-auto max-h-[600px] leading-relaxed bg-white">
                <code>{selectedFile.content}</code>
              </pre>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
