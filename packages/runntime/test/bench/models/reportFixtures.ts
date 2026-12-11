/** What the tests of the report and of its readers share. */
import type { KernelAb, ParityFamily } from '../../../bench/models/report.ts';
import type { BenchResult, BenchRow } from '../../../bench/models/result.ts';
import type { AbRun, CaseResult } from '../../../bench/stats.ts';

/** A result of one comparison with `rows`, each value printed with one
 *  decimal and ` ms`. */
export const resultOf = (rows: BenchRow[], fields: Partial<BenchResult> = {}): BenchResult => ({
  model: 'whisper',
  date: '2026-12-10',
  machine: 'Apple M2 Pro, 16 GB',
  browser: 'Chromium 156, WebGPU on apple metal-3',
  engines: { ruNNtime: '37564006', 'ONNX Runtime': '1.23.0' },
  comparisons: [
    {
      title: 'The model alone',
      method: 'Four clips, the median.',
      metrics: [{ id: 'ms', label: 'Encoder', unit: ' ms', digits: 1, better: 'lower' }],
      rows,
    },
  ],
  ...fields,
});

/** Two columns of a table as the harness writes it, cells of ` / ` and all. */
export const TABLE = [
  '| variant | encoder: 1 − cos (mean / p99 / max) | result |',
  '| --- | --- | --- |',
  '| F16 | 3.2e-6 / 7.8e-6 / 7.8e-6 | pass |',
  '| F16, the first conv weight back to front | 4.9e-1 / 5.6e-1 / 5.6e-1 | fails, as it has to |',
  '',
].join('\n');

/** A parity family of one variant, with the table of its run. */
export const family: ParityFamily = {
  manifest: {
    family: 'whisper-tiny',
    reference: { repo: 'openai/whisper-tiny', revision: '169d4a43', dtype: 'f32' },
    inputs: { source: 'LibriSpeech test-clean', license: 'CC BY 4.0', count: 40 },
    settings: { maxSeconds: 30 },
    variants: [
      {
        name: 'F16',
        config: { modelPath: 'whisper-tiny.safetensors' },
        thresholds: {
          tokenMismatches: { value: 0.01, source: 'methodology default' },
          logits: { value: 3, timesNoise: true, source: 'the noise in meta.json' },
          encoder: {
            value: 9,
            timesNoise: 'f16',
            max: 0.001,
            source: 'the f16 noise in meta.json',
            knownIssue: 'conv rounds early',
          },
        },
        margins: { logitGap: { value: 3, timesNoise: 'f16', source: 'the logit gap noise' } },
      },
    ],
  },
  results: { table: TABLE, day: '2026-12-08' },
};

/** Cases of a kernel A/B: one same, one slower, one faster, one that failed. */
export const AB_CASES: CaseResult[] = [
  {
    kernel: 'matmul',
    case: 'gemv 384',
    comparison: { aUs: 12.5, bUs: 12.4, delta: -0.008, noise: 0.03, verdict: 'same' },
    maxAbsDiff: 0,
  },
  {
    kernel: 'matmul',
    case: 'tiled 1500x384',
    comparison: { aUs: 200, bUs: 260, delta: 0.3, noise: 0.05, verdict: 'slower' },
    maxAbsDiff: 0,
  },
  {
    kernel: 'matmul',
    case: 'plain 3x5',
    comparison: { aUs: 40, bUs: 30, delta: -0.25, noise: 0.03, verdict: 'faster' },
    maxAbsDiff: 0.0015,
  },
  { kernel: 'conv', case: 'conv1d', note: 'failed: device lost' },
];

/** A kernel A/B of `AB_CASES` on the commit of `resultOf`, with the fields
 *  of `run` over it. */
export const abOf = (run: Partial<AbRun> = {}, cases = AB_CASES): KernelAb => ({
  run: {
    base: 'main',
    baseCommit: '65e316e5',
    head: '37564006',
    dirty: false,
    kernels: ['conv', 'matmul'],
    leftOut: [],
    ...run,
  },
  cases,
  day: '2026-12-11',
});

/** Where the weights files of the tests are on the Hub. */
export const HUB = 'https://huggingface.co/software-mansion/runntime-whisper/resolve/main';
