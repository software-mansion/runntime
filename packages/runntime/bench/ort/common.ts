/** What the ruNNtime vs ONNX Runtime Web cases share: the devices, the ORT
 *  sessions in each IO mode, the interleaved wall-clock timing loop, the
 *  output match and the results file.
 *
 *  A call is timed from CPU typed arrays in to a CPU Float32Array out, with
 *  performance.now() around the whole call, upload and readback included. */
import tgpu, { type TgpuRoot } from 'typegpu';
import { inject } from 'vitest';
import { commands } from 'vitest/browser';
import { initRunntime, type RunntimeExecutor } from '../../src/core/index.ts';

type Ort = typeof import('onnxruntime-web');
type Tensor = import('onnxruntime-web').Tensor;
type Session = import('onnxruntime-web').InferenceSession;

declare module 'vitest' {
  export interface ProvidedContext {
    ortModelsDir: string;
    ortDist: string;
    ortResultsDir: string;
    gitHead: string;
    benchEps: string;
    benchRounds: number;
    benchRoundMs: number;
    benchOnly: string;
    benchProfile: string;
    benchArgs: string;
    minilmShapes: string;
    minilmReal: string;
  }
}

export const modelUrl = (file: string) => `/@fs${inject('ortModelsDir')}/${file}`;

export async function fetchF32(file: string): Promise<Float32Array> {
  const res = await fetch(modelUrl(file));
  if (!res.ok) throw new Error(`missing ${file}: run bench/ort/download.sh`);
  return new Float32Array(await res.arrayBuffer());
}

// --- ruNNtime -------------------------------------------------------------

let runntimeSetup: Promise<{ root: TgpuRoot; ex: RunntimeExecutor }> | undefined;

/** The device the way an app gets it: shader-f16 and subgroups requested as
 *  optional, like the docs' tgpu.init. */
export function runntimeDevice() {
  runntimeSetup ??= tgpu
    .init({ device: { optionalFeatures: ['shader-f16', 'subgroups'] } })
    .then((root) => ({ root, ex: initRunntime(root) }));
  return runntimeSetup;
}

// --- ONNX Runtime Web -----------------------------------------------------

/** The two WebGPU backends onnxruntime-web ships: the native C++ WebGPU EP
 *  (`onnxruntime-web/webgpu`, what transformers.js 4 imports) and the older
 *  JS one (JSEP, the package's default entry). */
export type Ep = 'native' | 'jsep';

const ortModules = new Map<Ep, Promise<Ort>>();

export function ortModule(ep: Ep): Promise<Ort> {
  let m = ortModules.get(ep);
  if (!m) {
    m = (
      ep === 'native'
        ? (import('onnxruntime-web/webgpu') as Promise<Ort>)
        : import('onnxruntime-web')
    ).then((ort) => {
      ort.env.wasm.wasmPaths = `/@fs${inject('ortDist')}`;
      ort.env.logLevel = 'error';
      return ort;
    });
    ortModules.set(ep, m);
  }
  return m;
}

export async function ortDevice(ort: Ort): Promise<GPUDevice> {
  return (await (ort.env.webgpu as unknown as { device: Promise<GPUDevice> | GPUDevice })
    .device) as GPUDevice;
}

export interface OrtSessionOpts {
  ep: Ep;
  file: string;
  /** Fixes the symbolic dims, so ORT can fold shapes at load. */
  staticDims?: Record<string, number>;
  graphCapture?: boolean;
  preferredOutputLocation?: Record<string, 'cpu' | 'gpu-buffer'> | 'gpu-buffer';
}

export async function ortSession(o: OrtSessionOpts): Promise<{ ort: Ort; session: Session }> {
  const ort = await ortModule(o.ep);
  const session = await ort.InferenceSession.create(modelUrl(o.file), {
    // An options object, not the bare 'webgpu' string: only the object form
    // passes enableGraphCapture on to the native EP.
    executionProviders: [{ name: 'webgpu' }],
    graphOptimizationLevel: 'all',
    ...(o.staticDims ? { freeDimensionOverrides: o.staticDims } : {}),
    ...(o.graphCapture ? { enableGraphCapture: true } : {}),
    ...(o.preferredOutputLocation ? { preferredOutputLocation: o.preferredOutputLocation } : {}),
  });
  return { ort, session };
}

export type FeedData = BigInt64Array | Float32Array;
export interface Feed {
  data: FeedData;
  dims: number[];
}

const typeOf = (data: FeedData) => (data instanceof BigInt64Array ? 'int64' : 'float32');

/** A GPU buffer on ORT's device wrapped as a tensor, filled with `feed`. */
export function gpuTensor(
  ort: Ort,
  device: GPUDevice,
  feed: Feed,
): { tensor: Tensor; buffer: GPUBuffer } {
  const buffer = device.createBuffer({
    size: Math.ceil(feed.data.byteLength / 16) * 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buffer, 0, feed.data as GPUAllowSharedBufferSource);
  const tensor = ort.Tensor.fromGpuBuffer(buffer, { dataType: typeOf(feed.data), dims: feed.dims });
  return { tensor, buffer };
}

/** Reads a GPU buffer back the way any WebGPU app does: copy to a mappable
 *  buffer in one submit, map, copy out. */
export async function readGpu(
  device: GPUDevice,
  src: GPUBuffer,
  bytes: number,
  staging: GPUBuffer,
) {
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, 0, staging, 0, bytes);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ, 0, bytes);
  const out = new Float32Array(staging.getMappedRange(0, bytes).slice(0));
  staging.unmap();
  return out;
}

export type OrtMode = 'cpu' | 'cpu-static' | 'graph';

/** A runner for a model with CPU feeds and one output read on the CPU, in
 *  one of three modes:
 *  - cpu: plain session.run on CPU tensors, the output comes back on the CPU.
 *  - cpu-static: the same with freeDimensionOverrides set to the input dims.
 *  - graph: graph capture with static dims; inputs and output are GPU
 *    buffers, inputs written with writeBuffer, the output read back after
 *    each run. ORT's fastest path for a fixed shape. */
export async function ortRunner(o: {
  ep: Ep;
  file: string;
  mode: OrtMode;
  staticDims: Record<string, number>;
  feeds: Record<string, Feed>;
  output: string;
  outputDims: number[];
}): Promise<Runner> {
  if (o.mode !== 'graph') {
    const { ort, session } = await ortSession({
      ep: o.ep,
      file: o.file,
      staticDims: o.mode === 'cpu-static' ? o.staticDims : undefined,
    });
    const feeds = Object.fromEntries(
      Object.entries(o.feeds).map(([k, f]) => [k, new ort.Tensor(typeOf(f.data), f.data, f.dims)]),
    );
    return {
      call: async () => {
        const out = await session.run(feeds, [o.output]);
        return out[o.output]!.data as Float32Array;
      },
      dispose: () => session.release(),
    };
  }
  if (o.ep !== 'native') throw new Error('graph capture needs the native WebGPU EP');
  const { ort, session } = await ortSession({
    ep: o.ep,
    file: o.file,
    staticDims: o.staticDims,
    graphCapture: true,
    preferredOutputLocation: 'gpu-buffer',
  });
  const device = await ortDevice(ort);
  const inputs = Object.entries(o.feeds).map(([k, f]) => ({ k, f, ...gpuTensor(ort, device, f) }));
  const outElems = o.outputDims.reduce((a, b) => a * b, 1);
  const out = gpuTensor(ort, device, { data: new Float32Array(outElems), dims: o.outputDims });
  const staging = device.createBuffer({
    size: outElems * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const feeds = Object.fromEntries(inputs.map((i) => [i.k, i.tensor]));
  const fetches = { [o.output]: out.tensor };
  return {
    call: async () => {
      for (const i of inputs)
        device.queue.writeBuffer(i.buffer, 0, i.f.data as GPUAllowSharedBufferSource);
      await session.run(feeds, fetches);
      return readGpu(device, out.buffer, outElems * 4, staging);
    },
    dispose: async () => {
      await session.release();
      for (const b of [...inputs.map((i) => i.buffer), out.buffer, staging]) b.destroy();
    },
  };
}

// --- Timing ---------------------------------------------------------------

export interface Runner {
  /** One full call: CPU input to CPU output. */
  call: () => Promise<Float32Array>;
  /** What the output match compares, built after timing from the last
   *  call. Defaults to the last call's output. */
  matchOutput?: () => Float32Array;
  dispose: () => void | Promise<void>;
}

export interface Row {
  engine: 'ruNNtime' | 'ORT';
  /** Weights precision, e.g. f16, fp32, q4. */
  precision: string;
  /** ORT backend, IO mode and session options, or ruNNtime's path. */
  config: string;
  make: () => Promise<Runner>;
}

export interface RowResult {
  engine: string;
  precision: string;
  config: string;
  error?: string;
  samplesMs: number[];
  roundMediansMs: number[];
  /** Tries it took to build and warm up, when more than one. */
  attempts?: number;
  medianMs?: number;
  p10Ms?: number;
  p90Ms?: number;
  match?: {
    maxAbsDiff: number;
    cosine: number;
    nonFinite: number;
    extra?: Record<string, unknown>;
  };
}

export const quantile = (xs: readonly number[], q: number) => {
  const s = [...xs].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo]! + (s[hi]! - s[lo]!) * (pos - lo);
};

/** Max abs diff and cosine over the finite pairs, plus how many values of
 *  `got` are NaN or infinite. */
export function compareOutputs(got: Float32Array, want: Float32Array) {
  if (got.length < want.length)
    throw new Error(`output has ${got.length} values, want ${want.length}`);
  let maxAbsDiff = 0;
  let dot = 0;
  let gg = 0;
  let ww = 0;
  let nonFinite = 0;
  for (let i = 0; i < want.length; i++) {
    const g = got[i]!;
    const w = want[i]!;
    if (!Number.isFinite(g)) {
      nonFinite++;
      continue;
    }
    maxAbsDiff = Math.max(maxAbsDiff, Math.abs(g - w));
    dot += g * w;
    gg += g * g;
    ww += w * w;
  }
  // NaN when `got` is all zeros.
  return { maxAbsDiff, cosine: dot / Math.sqrt(gg * ww), nonFinite };
}

export interface TimingOpts {
  /** Warm-up per row: at least this many calls and this many ms. */
  warmupCalls: number;
  warmupMs: number;
  /** Rounds over all rows; the order rotates and flips every round. */
  rounds: number;
  /** Wall time one row's timed calls take per round, which sets the count. */
  roundMs: number;
  minCalls: number;
  maxCalls: number;
  /** Untimed calls each row makes when its turn starts in a round. */
  switchCalls: number;
}

export const DEFAULT_TIMING: TimingOpts = {
  warmupCalls: 10,
  warmupMs: 1000,
  rounds: inject('benchRounds'),
  roundMs: inject('benchRoundMs'),
  minCalls: 10,
  maxCalls: 200,
  switchCalls: 2,
};

/** Builds every row, warms it up, then times all rows in interleaved rounds
 *  so GPU clock changes hit every engine alike. `reference` names the row
 *  whose output the others are compared with. */
export async function runCase(
  name: string,
  rows: Row[],
  opts: {
    reference: (r: Row) => boolean;
    timing?: TimingOpts;
    describe: Record<string, unknown> | (() => Record<string, unknown>);
    extraMatch?: (got: Float32Array, want: Float32Array) => Record<string, unknown>;
  },
): Promise<RowResult[]> {
  const t = opts.timing ?? DEFAULT_TIMING;
  const live: {
    row: Row;
    runner: Runner;
    result: RowResult;
    calls: number;
    last?: Float32Array;
  }[] = [];
  const failed: RowResult[] = [];
  const only = inject('benchOnly');
  const picked = only
    ? rows.filter((r) => new RegExp(only).test(`${r.engine} ${r.precision} ${r.config}`))
    : rows;
  for (const row of picked) {
    const result: RowResult = {
      engine: row.engine,
      precision: row.precision,
      config: row.config,
      samplesMs: [],
      roundMediansMs: [],
    };
    // ORT's graph-capture path now and then hands back an output it
    // allocated itself instead of the bound one, and the run throws. A fresh
    // session usually works, so a row gets three tries before it counts as
    // failed.
    for (let attempt = 1; attempt <= 3; attempt++) {
      let runner: Runner | undefined;
      try {
        runner = await row.make();
        // Warm-up: compiles every pipeline and lets the allocator settle.
        const start = performance.now();
        let n = 0;
        let last = await runner.call();
        while (++n < t.warmupCalls || performance.now() - start < t.warmupMs) {
          last = await runner.call();
        }
        const oneMs = (performance.now() - start) / n;
        const calls = Math.max(t.minCalls, Math.min(t.maxCalls, Math.round(t.roundMs / oneMs)));
        if (attempt > 1) result.attempts = attempt;
        live.push({ row, runner, result, calls, last });
        console.log(
          `[${name}] ready ${row.engine} ${row.precision} ${row.config}: ~${oneMs.toFixed(2)} ms, ${calls} calls/round`,
        );
        break;
      } catch (err) {
        result.error = String((err as Error)?.message ?? err).slice(0, 400);
        console.log(
          `[${name}] attempt ${attempt} FAILED ${row.engine} ${row.precision} ${row.config}: ${result.error}`,
        );
        try {
          await runner?.dispose();
        } catch {
          // A runner that failed to warm up may not dispose cleanly either.
        }
        if (attempt === 3) failed.push(result);
        else delete result.error;
      }
    }
  }
  for (let r = 0; r < t.rounds; r++) {
    const order = live.map((_, i) => live[(i + r) % live.length]!);
    if (r % 2) order.reverse();
    for (const l of order) {
      if (l.result.error) continue;
      const xs: number[] = [];
      try {
        // Untimed calls after switching engines.
        for (let i = 0; i < t.switchCalls; i++) await l.runner.call();
        for (let i = 0; i < l.calls; i++) {
          const t0 = performance.now();
          l.last = await l.runner.call();
          xs.push(performance.now() - t0);
        }
      } catch (err) {
        l.result.error = `failed in round ${r + 1}: ${String((err as Error)?.message ?? err).slice(0, 300)}`;
        console.log(
          `[${name}] ${l.row.engine} ${l.row.precision} ${l.row.config} ${l.result.error}`,
        );
        continue;
      }
      l.result.samplesMs.push(...xs);
      l.result.roundMediansMs.push(quantile(xs, 0.5));
    }
    console.log(`[${name}] round ${r + 1}/${t.rounds} done`);
  }
  const ref = live.find((l) => opts.reference(l.row));
  for (const l of live)
    if (l.runner.matchOutput && !l.result.error) l.last = l.runner.matchOutput();
  for (const l of live) {
    const s = l.result.samplesMs;
    l.result.medianMs = quantile(s, 0.5);
    l.result.p10Ms = quantile(s, 0.1);
    l.result.p90Ms = quantile(s, 0.9);
    if (ref?.last && l.last) {
      l.result.match = {
        ...compareOutputs(l.last, ref.last),
        extra: opts.extraMatch?.(l.last, ref.last),
      };
    }
    await l.runner.dispose();
  }
  const results = [...live.map((l) => l.result), ...failed];
  await saveResults(name, results, {
    ...(typeof opts.describe === 'function' ? opts.describe() : opts.describe),
    reference: ref ? `${ref.row.engine} ${ref.row.precision} ${ref.row.config}` : 'none',
    timing: t,
  });
  printTable(name, results);
  return results;
}

/** What each side runs with: everything the adapter offers, the features
 *  ruNNtime's device got, and the features of the device ORT made. */
export async function gpuFeatures() {
  const adapter = await navigator.gpu.requestAdapter();
  const { root } = await runntimeDevice();
  const ort = await ortModule('native');
  let ortFeatures: string[] | string;
  try {
    ortFeatures = [...(await ortDevice(ort)).features].sort();
  } catch (err) {
    ortFeatures = `unavailable: ${String(err)}`;
  }
  return {
    adapterFeatures: adapter ? [...adapter.features].sort() : 'no adapter',
    runntimeFeatures: [...root.device.features].sort(),
    ortFeatures,
  };
}

async function saveResults(name: string, results: RowResult[], describe: Record<string, unknown>) {
  const { root } = await runntimeDevice();
  const adapterInfo = (root.device as GPUDevice & { adapterInfo?: GPUAdapterInfo }).adapterInfo;
  const ort = await ortModule('native');
  const stamp = new Date().toISOString().replace(/[:.]/g, '-');
  const doc = {
    case: name,
    date: new Date().toISOString(),
    gitHead: inject('gitHead'),
    userAgent: navigator.userAgent,
    adapter: adapterInfo && {
      vendor: adapterInfo.vendor,
      architecture: adapterInfo.architecture,
      description: adapterInfo.description,
    },
    profile: inject('benchProfile'),
    browserArgs: inject('benchArgs'),
    ...(await gpuFeatures()),
    ortVersion: ort.env.versions,
    crossOriginIsolated,
    ...describe,
    results,
  };
  console.log(
    `[${name}] profile ${doc.profile}: adapter ${JSON.stringify(doc.adapterFeatures)}; ruNNtime ${JSON.stringify(doc.runntimeFeatures)}; ORT ${JSON.stringify(doc.ortFeatures)}`,
  );
  await commands.writeFile(
    `${inject('ortResultsDir')}/${name}-${stamp}.json`,
    JSON.stringify(doc, null, 1),
  );
}

function printTable(name: string, results: RowResult[]) {
  const lines = [
    `\n== ${name}`,
    'engine    precision  config                                       median     p10     p90   maxAbsDiff  cosine    nonFinite',
  ];
  for (const r of results) {
    if (r.error) {
      lines.push(
        `${r.engine.padEnd(9)} ${r.precision.padEnd(10)} ${r.config.padEnd(43)} ERROR ${r.error.slice(0, 120)}`,
      );
      continue;
    }
    lines.push(
      `${r.engine.padEnd(9)} ${r.precision.padEnd(10)} ${r.config.padEnd(43)} ${r.medianMs!.toFixed(2).padStart(7)} ${r.p10Ms!.toFixed(2).padStart(7)} ${r.p90Ms!.toFixed(2).padStart(7)}   ${(r.match?.maxAbsDiff ?? NaN).toExponential(2).padStart(9)}  ${(r.match?.cosine ?? NaN).toFixed(6)}  ${r.match?.nonFinite ?? ''}`,
    );
  }
  console.log(lines.join('\n'));
}

export const ORT_PRECISIONS = ['fp32', 'fp16', 'q4', 'q4f16'] as const;
export type OrtPrecision = (typeof ORT_PRECISIONS)[number];
export const suffix = (p: OrtPrecision) => (p === 'fp32' ? '' : `_${p}`);

/** Which ORT backends to run; ORT_BENCH_EPS=native limits it. */
export const EPS: Ep[] = inject('benchEps')
  .split(',')
  .map((s) => s.trim() as Ep);
