/** versorMT-EU10 on a two-sentence English passage (33 tokens) into Polish:
 *  - encoder: token ids in, encoder output [33, 512] out, every decoder
 *    layer's cross K/V computed alongside.
 *  - decoder step: the 4 beams at position 24 against a 24-token
 *    self-attention cache and the passage's cross K/V, logits [4, 100000]
 *    out. The state is the PyTorch reference's own beam search at step 24,
 *    and every call feeds the same tokens at the same position, so each call
 *    does the same work.
 *  - translate: the whole beam search on the passage, ruNNtime only.
 *
 *  Model files come from the export script, in
 *  RUNNTIME_ORT_BENCH_DIR/versormt. */
import { expect, it } from 'vitest';
import {
  evalValues,
  gpuExecutor,
  tensor,
  toArray,
  type F32Buffer,
  type Value,
} from '../../src/core/internal.ts';
import { writeF16, writeF32 } from '../../src/core/gpu/buffers.ts';
import type { F16Buffer } from '../../src/core/kernels/common.ts';
import { ropeTables } from '../../src/zoo/shared/rope.ts';
import { parseConfig, type VersorMTConfig } from '../../src/zoo/versormt/config.ts';
import { ROPE_THETA, VersorMT, type CrossKV, type SelfKV } from '../../src/zoo/versormt/model.ts';
import { BeamSearch, topFromLogits } from '../../src/zoo/versormt/beam.ts';
import { createTranslator } from '../../src/zoo/versormt/translator.ts';
import {
  fetchF32,
  gpuTensor,
  modelUrl,
  ortDevice,
  ortSession,
  readGpu,
  runCase,
  runntimeDevice,
  type Feed,
  type Row,
  type Runner,
} from './common.ts';

const DIR = 'versormt';
const LAYERS = 3;
const HEADS = 8;
const HEAD_DIM = 64;
const D = HEADS * HEAD_DIM;
const BEAM = 4;
const VOCAB = 100_000;

interface Meta {
  ids: number[];
  src: string;
  tgt: string;
  step: number;
  step_tokens: number[];
  bench_translation_ids: number[];
  cases: {
    src: string;
    tgt: string;
    text: string;
    ids: number[];
    out_ids: number[];
    out: string;
  }[];
}

const meta: Promise<Meta> = fetch(modelUrl(`${DIR}/meta.json`)).then((r) => r.json());
const config: Promise<VersorMTConfig> = fetch(modelUrl(`${DIR}/config.json`))
  .then((r) => r.json())
  .then(parseConfig);

/** f32 and f16 load the float checkpoint; int8 and int4 the quantized files
 *  (every Linear but the experts and the router), with f16 math. */
type Precision = 'f32' | 'f16' | 'int8' | 'int4';
const PRECISIONS = ['f32', 'f16', 'int8', 'int4'] as const;
const FILES: Record<Precision, string> = {
  f32: 'model.safetensors',
  f16: 'model.safetensors',
  int8: 'model.int8.safetensors',
  int4: 'model.int4.safetensors',
};
const dtypeOf = (p: Precision) => (p === 'f32' ? 'f32' : 'f16');
const models = new Map<Precision, Promise<VersorMT>>();
function loadModel(precision: Precision): Promise<VersorMT> {
  let m = models.get(precision);
  if (!m) {
    m = (async () => {
      const { root } = await runntimeDevice();
      const model = new VersorMT(await config);
      if (precision !== 'f32') model.half(root);
      const warn = console.warn;
      const warnings: unknown[] = [];
      console.warn = (...args: unknown[]) => warnings.push(args.join(' '));
      try {
        await model.loadStateDict(modelUrl(`${DIR}/${FILES[precision]}`), { root });
      } finally {
        console.warn = warn;
      }
      const quantized = [...model.storageParameters()].filter(
        ([, p]) => p.shape.dtype === 'quantW',
      );
      console.log(
        `[versormt ${precision}] loaded ${FILES[precision]}: ${quantized.length} quantized weights, warnings ${JSON.stringify(warnings)}`,
      );
      return model;
    })();
    models.set(precision, m);
  }
  return m;
}

const argmax = (xs: Float32Array) => {
  let best = 0;
  for (let i = 1; i < xs.length; i++) if (xs[i]! > xs[best]!) best = i;
  return best;
};

/** Writes `data` into a captured input buffer of either float width. */
function writeInput(
  root: Awaited<ReturnType<typeof runntimeDevice>>['root'],
  v: Value,
  data: Float32Array,
) {
  if (v.shape.dtype === 'f16') writeF16(root, v.buffer as F16Buffer, data);
  else writeF32(root, v.buffer as F32Buffer, data);
}

// --- Encoder --------------------------------------------------------------

async function encoderRows(): Promise<Row[]> {
  const m = await meta;
  const cfg = await config;
  const n = m.ids.length;
  const x = cfg.languages.indexOf(m.src);
  const y = cfg.languages.indexOf(m.tgt);
  const rows: Row[] = [];
  for (const precision of PRECISIONS) {
    const setup = async () => {
      const { root } = await runntimeDevice();
      const model = await loadModel(precision);
      const rope = ropeTables(n, HEAD_DIM, ROPE_THETA);
      const cos = tensor(root, rope.cos, [n, HEAD_DIM]);
      const sin = tensor(root, rope.sin, [n, HEAD_DIM]);
      const upload = (data: Float32Array) =>
        tensor(root, data, {
          elems: data.length,
          dtype: dtypeOf(precision),
          dims: [n, cfg.embeddingDim],
        });
      return { root, model, cos, sin, upload };
    };
    rows.push({
      engine: 'ruNNtime',
      precision,
      config: 'eager: embed, upload, forward, toArray',
      make: async (): Promise<Runner> => {
        const { root, model, cos, sin, upload } = await setup();
        const ex = gpuExecutor(root);
        return {
          call: async () => {
            const emb = upload(model.embed(m.ids));
            const memory = model.encode(emb, x, y, cos, sin);
            const cross = model.crossKV(memory, y).flatMap((c) => [c.k, c.v]);
            const read = ex.readbackOnSubmit(memory);
            evalValues([memory, ...cross], ex);
            const out = await read;
            ex.releaseValues([memory, ...cross]);
            emb.buffer.destroy();
            return out;
          },
          dispose: () => {
            ex.dispose();
            cos.buffer.destroy();
            sin.buffer.destroy();
          },
        };
      },
    });
    rows.push({
      engine: 'ruNNtime',
      precision,
      config: 'replay: recorded forward, embeddings rewritten',
      make: async (): Promise<Runner> => {
        const { root, model, cos, sin, upload } = await setup();
        const ex = gpuExecutor(root);
        const emb = upload(model.embed(m.ids));
        const cap = ex.captureFrame(() => {
          const memory = model.encode(emb, x, y, cos, sin);
          const cross = model.crossKV(memory, y).flatMap((c) => [c.k, c.v]);
          evalValues([memory, ...cross], ex);
          return memory;
        });
        await cap.ready;
        return {
          call: () => {
            writeInput(root, emb, model.embed(m.ids));
            const out = ex.readbackOnSubmit(cap.targets);
            cap.replay();
            return out;
          },
          dispose: () => {
            ex.dispose();
            for (const v of [emb, cos, sin]) v.buffer.destroy();
          },
        };
      },
    });
  }
  const feeds = (): Record<string, Feed> => ({
    input_ids: { data: BigInt64Array.from(m.ids, BigInt), dims: [1, n] },
    src_lang: { data: BigInt64Array.from([BigInt(x)]), dims: [1] },
    tgt_lang: { data: BigInt64Array.from([BigInt(y)]), dims: [1] },
  });
  const crossNames = Array.from({ length: LAYERS }, (_, i) => [
    `cross_k${i}`,
    `cross_v${i}`,
  ]).flat();
  for (const precision of ['fp32', 'fp16'] as const) {
    for (const mode of ['cpu', 'gpu-io', 'graph'] as const) {
      rows.push({
        engine: 'ORT',
        precision,
        config: `native ${mode}`,
        make: () =>
          ortEncoderRunner(
            `${DIR}/versormt-encoder${precision === 'fp16' ? '_fp16' : ''}.onnx`,
            mode,
            feeds(),
            n,
            crossNames,
          ),
      });
    }
  }
  return rows;
}

/** - cpu: CPU feeds, every output back on the CPU.
 *  - gpu-io: CPU feeds, outputs left on the GPU, the memory read back.
 *  - graph: graph capture with static dims, every input and output a bound
 *    GPU buffer, the ids written in place and the memory read back. */
async function ortEncoderRunner(
  file: string,
  mode: 'cpu' | 'gpu-io' | 'graph',
  feeds: Record<string, Feed>,
  n: number,
  crossNames: string[],
): Promise<Runner> {
  const staticDims = { src_len: n };
  if (mode !== 'graph') {
    const { ort, session } = await ortSession({
      ep: 'native',
      file,
      staticDims: mode === 'gpu-io' ? staticDims : undefined,
      preferredOutputLocation: mode === 'gpu-io' ? 'gpu-buffer' : undefined,
    });
    const cpuFeeds = Object.fromEntries(
      Object.entries(feeds).map(([k, f]) => [k, new ort.Tensor('int64', f.data, f.dims)]),
    );
    return {
      call: async () => {
        const out = await session.run(cpuFeeds);
        const memory = (await out.memory!.getData()) as Float32Array;
        if (mode === 'gpu-io') for (const t of Object.values(out)) t.dispose();
        return memory;
      },
      dispose: () => session.release(),
    };
  }
  const { ort, session } = await ortSession({
    ep: 'native',
    file,
    staticDims,
    graphCapture: true,
    preferredOutputLocation: 'gpu-buffer',
  });
  const device = await ortDevice(ort);
  const inputs = Object.entries(feeds).map(([k, f]) => ({ k, f, ...gpuTensor(ort, device, f) }));
  const outputs = [
    ['memory', [1, n, D]] as const,
    ...crossNames.map((name) => [name, [1, HEADS, n, HEAD_DIM]] as const),
  ].map(([name, dims]) => ({
    name,
    ...gpuTensor(ort, device, {
      data: new Float32Array(dims.reduce((a, b) => a * b, 1)),
      dims: [...dims],
    }),
  }));
  const staging = device.createBuffer({
    size: n * D * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const ortFeeds = Object.fromEntries(inputs.map((i) => [i.k, i.tensor]));
  const fetches = Object.fromEntries(outputs.map((o) => [o.name, o.tensor]));
  return {
    call: async () => {
      for (const i of inputs)
        device.queue.writeBuffer(i.buffer, 0, i.f.data as GPUAllowSharedBufferSource);
      await session.run(ortFeeds, fetches);
      return readGpu(device, outputs[0]!.buffer, n * D * 4, staging);
    },
    dispose: async () => {
      await session.release();
      for (const b of [...inputs, ...outputs]) b.buffer.destroy();
      staging.destroy();
    },
  };
}

// --- Decoder step -----------------------------------------------------------

/** The reference's state at the timed step, as the export script saved it. */
interface StepState {
  /** past_k{i}, past_v{i} [4, 8, P, 64], cross_k{i}, cross_v{i} [1, 8, T, 64]. */
  tensors: Record<string, Float32Array>;
  srcLen: number;
}

let stepState: Promise<StepState> | undefined;
function loadStepState(): Promise<StepState> {
  stepState ??= (async () => {
    const m = await meta;
    const tensors: Record<string, Float32Array> = {};
    for (let i = 0; i < LAYERS; i++) {
      for (const name of ['past_k', 'past_v', 'cross_k', 'cross_v']) {
        tensors[`${name}${i}`] = await fetchF32(`${DIR}/${name}${i}.f32`);
      }
    }
    return { tensors, srcLen: m.ids.length };
  })();
  return stepState;
}

/** [rows, heads, len, headDim] to [len, rows·heads·headDim]: row t holds every
 *  beam's heads side by side, the model's cache layout. */
function headsToRows(x: Float32Array, rows: number, len: number): Float32Array {
  const out = new Float32Array(rows * HEADS * len * HEAD_DIM);
  for (let r = 0; r < rows; r++) {
    for (let h = 0; h < HEADS; h++) {
      for (let t = 0; t < len; t++) {
        const src = ((r * HEADS + h) * len + t) * HEAD_DIM;
        out.set(x.subarray(src, src + HEAD_DIM), t * rows * D + r * D + h * HEAD_DIM);
      }
    }
  }
  return out;
}

/** The model's caches and cross K/V filled from the reference state, and the
 *  step inputs: the rope rows of the step's position and the tokens' rows. */
async function runntimeStepSetup(precision: Precision) {
  const { root } = await runntimeDevice();
  const model = await loadModel(precision);
  const cfg = await config;
  const m = await meta;
  const s = await loadStepState();
  const P = m.step;
  const act = (data: Float32Array, dims: [number, number]) =>
    tensor(root, data, { elems: data.length, dtype: dtypeOf(precision), dims });
  const caches: SelfKV[] = [];
  const cross: CrossKV[] = [];
  for (let i = 0; i < LAYERS; i++) {
    const cache = (name: string) => {
      const full = new Float32Array(cfg.maxLength * BEAM * D);
      full.set(headsToRows(s.tensors[`${name}${i}`]!, BEAM, P));
      return act(full, [cfg.maxLength, BEAM * D]);
    };
    caches.push({ k: cache('past_k'), v: cache('past_v') });
    cross.push({
      k: act(headsToRows(s.tensors[`cross_k${i}`]!, 1, s.srcLen), [s.srcLen, D]),
      v: act(headsToRows(s.tensors[`cross_v${i}`]!, 1, s.srcLen), [s.srcLen, D]),
    });
  }
  const rope = ropeTables(P + 1, HEAD_DIM, ROPE_THETA);
  const row = (table: Float32Array) => {
    const out = new Float32Array(BEAM * HEAD_DIM);
    for (let b = 0; b < BEAM; b++)
      out.set(table.subarray(P * HEAD_DIM, (P + 1) * HEAD_DIM), b * HEAD_DIM);
    return tensor(root, out, [BEAM, HEAD_DIM]);
  };
  const cos = row(rope.cos);
  const sin = row(rope.sin);
  const owned = [
    ...caches.flatMap((c) => [c.k, c.v]),
    ...cross.flatMap((c) => [c.k, c.v]),
    cos,
    sin,
  ];
  return {
    root,
    model,
    caches,
    cross,
    cos,
    sin,
    P,
    tokens: m.step_tokens,
    act,
    dispose: () => {
      for (const v of owned) v.buffer.destroy();
    },
  };
}

function runntimeStepRows(): Row[] {
  const rows: Row[] = [];
  for (const precision of PRECISIONS) {
    rows.push({
      engine: 'ruNNtime',
      precision,
      config: 'eager: embed, upload, step, logits toArray',
      make: async (): Promise<Runner> => {
        const s = await runntimeStepSetup(precision);
        const ex = gpuExecutor(s.root);
        return {
          call: async () => {
            const emb = s.act(s.model.embed(s.tokens), [BEAM, s.model.cfg.embeddingDim]);
            const logits = s.model.stepLogits(emb, undefined, s.cos, s.sin, s.caches, s.cross, s.P);
            const y = await toArray(logits, ex);
            ex.releaseValues([logits]);
            emb.buffer.destroy();
            return y;
          },
          dispose: () => {
            ex.dispose();
            s.dispose();
          },
        };
      },
    });
    rows.push({
      engine: 'ruNNtime',
      precision,
      config: 'replay: recorded step, embeddings rewritten',
      make: async (): Promise<Runner> => {
        const s = await runntimeStepSetup(precision);
        const ex = gpuExecutor(s.root);
        const emb = s.act(s.model.embed(s.tokens), [BEAM, s.model.cfg.embeddingDim]);
        const cap = ex.captureFrame(() => {
          const logits = s.model.stepLogits(emb, undefined, s.cos, s.sin, s.caches, s.cross, s.P);
          evalValues([logits], ex);
          return logits;
        });
        await cap.ready;
        return {
          call: () => {
            writeInput(s.root, emb, s.model.embed(s.tokens));
            const y = ex.readbackOnSubmit(cap.targets);
            cap.replay();
            return y;
          },
          dispose: () => {
            ex.dispose();
            emb.buffer.destroy();
            s.dispose();
          },
        };
      },
    });
  }
  return rows;
}

type StepMode = 'cpu' | 'gpu-kv' | 'graph';

/** One decoder step at the timed position:
 *  - cpu: every past and cross K/V goes up from the CPU and every present
 *    comes back.
 *  - gpu-kv: past and cross K/V stay on the GPU, presents stay there too,
 *    only the tokens go up and the logits come back. What transformers.js
 *    does.
 *  - graph: graph capture with static dims, every input and output a bound
 *    GPU buffer, the tokens written in place and the logits read back. */
async function ortStepRunner(file: string, mode: StepMode): Promise<Runner> {
  const s = await loadStepState();
  const m = await meta;
  const P = m.step;
  const tokens: Feed = { data: BigInt64Array.from(m.step_tokens, BigInt), dims: [BEAM, 1] };
  const position: Feed = { data: BigInt64Array.from([BigInt(P)]), dims: [1] };
  const state: Record<string, Feed> = Object.fromEntries(
    Object.entries(s.tensors).map(([name, data]) => [
      name,
      {
        data,
        dims: name.startsWith('past') ? [BEAM, HEADS, P, HEAD_DIM] : [1, HEADS, s.srcLen, HEAD_DIM],
      },
    ]),
  );
  const presentNames = Array.from({ length: LAYERS }, (_, i) => [
    `present_k${i}`,
    `present_v${i}`,
  ]).flat();
  const staticDims = { past_len: P, src_len: s.srcLen };
  if (mode === 'cpu') {
    const { ort, session } = await ortSession({ ep: 'native', file });
    const feeds = Object.fromEntries(
      Object.entries({ tokens, position, ...state }).map(([k, f]) => [
        k,
        new ort.Tensor(f.data instanceof BigInt64Array ? 'int64' : 'float32', f.data, f.dims),
      ]),
    );
    return {
      call: async () => (await session.run(feeds)).logits!.data as Float32Array,
      dispose: () => session.release(),
    };
  }
  if (mode === 'gpu-kv') {
    const { ort, session } = await ortSession({
      ep: 'native',
      file,
      preferredOutputLocation: Object.fromEntries(
        presentNames.map((n) => [n, 'gpu-buffer' as const]),
      ),
    });
    const device = await ortDevice(ort);
    const gpuState = Object.entries(state).map(([k, f]) => [k, gpuTensor(ort, device, f)] as const);
    const stateFeeds = Object.fromEntries(gpuState.map(([k, g]) => [k, g.tensor]));
    return {
      call: async () => {
        const out = await session.run({
          ...stateFeeds,
          tokens: new ort.Tensor('int64', tokens.data, tokens.dims),
          position: new ort.Tensor('int64', position.data, position.dims),
        });
        for (const n of presentNames) out[n]!.dispose();
        return out.logits!.data as Float32Array;
      },
      dispose: async () => {
        await session.release();
        for (const [, g] of gpuState) g.buffer.destroy();
      },
    };
  }
  const { ort, session } = await ortSession({
    ep: 'native',
    file,
    staticDims,
    graphCapture: true,
    preferredOutputLocation: 'gpu-buffer',
  });
  const device = await ortDevice(ort);
  const ins = Object.entries({ tokens, position, ...state }).map(
    ([k, f]) => [k, f, gpuTensor(ort, device, f)] as const,
  );
  const logits = gpuTensor(ort, device, {
    data: new Float32Array(BEAM * VOCAB),
    dims: [BEAM, VOCAB],
  });
  const presents = presentNames.map(
    (n) =>
      [
        n,
        gpuTensor(ort, device, {
          data: new Float32Array(BEAM * HEADS * (P + 1) * HEAD_DIM),
          dims: [BEAM, HEADS, P + 1, HEAD_DIM],
        }),
      ] as const,
  );
  const staging = device.createBuffer({
    size: BEAM * VOCAB * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const feeds = Object.fromEntries(ins.map(([k, , g]) => [k, g.tensor]));
  const fetches = {
    logits: logits.tensor,
    ...Object.fromEntries(presents.map(([k, g]) => [k, g.tensor])),
  };
  const tokenBuffer = ins.find(([k]) => k === 'tokens')![2].buffer;
  return {
    call: async () => {
      device.queue.writeBuffer(tokenBuffer, 0, tokens.data as GPUAllowSharedBufferSource);
      await session.run(feeds, fetches);
      return readGpu(device, logits.buffer, BEAM * VOCAB * 4, staging);
    },
    dispose: async () => {
      await session.release();
      for (const g of [logits, ...ins.map(([, , g]) => g), ...presents.map(([, g]) => g)])
        g.buffer.destroy();
      staging.destroy();
    },
  };
}

function stepRows(): Row[] {
  const rows = runntimeStepRows();
  for (const precision of ['fp32', 'fp16'] as const) {
    for (const mode of ['cpu', 'gpu-kv', 'graph'] as const) {
      rows.push({
        engine: 'ORT',
        precision,
        config: `native ${mode}`,
        make: () =>
          ortStepRunner(`${DIR}/versormt-step${precision === 'fp16' ? '_fp16' : ''}.onnx`, mode),
      });
    }
  }
  return rows;
}

// --- Cases -------------------------------------------------------------------

const describeCommon = async () => {
  const m = await meta;
  return {
    model: 'software-mansion/versorMT-EU10 (45M, 3-expert MoE decoder)',
    input: `${m.src}->${m.tgt}, ${m.ids.length} source tokens`,
    ruNNtimeWeights: 'model/safetensors/fp32/model.safetensors, f32 or f16 storage',
    ortWeights:
      'torch.onnx.export opset 17 of the reference; fp16 by onnxruntime.transformers.float16',
  };
};

it('versormt encoder', async () => {
  const common = await describeCommon();
  const memory = await fetchF32(`${DIR}/memory.f32`);
  await runCase('versormt-encoder', await encoderRows(), {
    reference: (r) => r.engine === 'ORT' && r.precision === 'fp32' && r.config.endsWith(' cpu'),
    describe: { ...common, output: 'memory [33, 512], cross K/V computed too' },
    extraMatch: (got) => {
      let maxAbsDiffTorch = 0;
      for (let i = 0; i < memory.length; i++) {
        maxAbsDiffTorch = Math.max(maxAbsDiffTorch, Math.abs(got[i]! - memory[i]!));
      }
      return { maxAbsDiffTorch };
    },
  });
});

it('versormt decoder step', async () => {
  const common = await describeCommon();
  const m = await meta;
  const want = await fetchF32(`${DIR}/logits.f32`);
  const top1 = (xs: Float32Array) =>
    Array.from({ length: BEAM }, (_, b) => argmax(xs.subarray(b * VOCAB, (b + 1) * VOCAB)));
  await runCase('versormt-decoder-step', stepRows(), {
    reference: (r) => r.engine === 'ORT' && r.precision === 'fp32' && r.config.endsWith(' cpu'),
    describe: {
      ...common,
      input: `${common.input}; tokens ${m.step_tokens} at position ${m.step}, self K/V of ${m.step} tokens per beam and cross K/V on the GPU (except ORT cpu)`,
      output: `logits [${BEAM}, ${VOCAB}]`,
    },
    extraMatch: (got) => {
      let maxAbsDiffTorch = 0;
      for (let i = 0; i < want.length; i++) {
        maxAbsDiffTorch = Math.max(maxAbsDiffTorch, Math.abs(got[i]! - want[i]!));
      }
      return { maxAbsDiffTorch, top1: top1(got).join(','), top1Torch: top1(want).join(',') };
    },
  });
});

it('versormt translations match PyTorch', async () => {
  const m = await meta;
  // The CPU share of a step: one beam advance over [4, vocab] logits.
  const logits = await fetchF32(`${DIR}/logits.f32`);
  const cpu: number[] = [];
  for (let i = 0; i < 30; i++) {
    const search = new BeamSearch(await config);
    const t0 = performance.now();
    search.advance((r, banned) =>
      topFromLogits(logits.subarray(r * VOCAB, (r + 1) * VOCAB), BEAM, banned),
    );
    cpu.push(performance.now() - t0);
  }
  cpu.sort((a, b) => a - b);
  console.log(`[versormt] beam advance on the CPU: median ${cpu[15]!.toFixed(2)} ms`);
  const { root } = await runntimeDevice();
  for (const precision of PRECISIONS) {
    const translator = createTranslator(await loadModel(precision), root);
    let same = 0;
    for (const c of m.cases) {
      const out = await translator.translate(c.ids, c.src, c.tgt);
      const match = out.ids.join(' ') === c.out_ids.join(' ');
      same += match ? 1 : 0;
      console.log(
        `[versormt ${precision}] ${c.src}->${c.tgt} ${match ? 'same' : 'DIFFERENT'} encode ${out.timings.encodeMs.toFixed(1)} ms, decode ${out.timings.decodeMs.toFixed(1)} ms / ${out.timings.steps} steps` +
          (match ? '' : `\n  got  ${out.ids.join(' ')}\n  want ${c.out_ids.join(' ')}`),
      );
    }
    // Timed: the passage, after the runs above warmed every pipeline.
    const passage = m.cases[m.cases.length - 1]!;
    const times: number[] = [];
    for (let i = 0; i < 5; i++) {
      const t0 = performance.now();
      const out = await translator.translate(passage.ids, passage.src, passage.tgt);
      times.push(performance.now() - t0);
      if (i === 4)
        console.log(`[versormt ${precision}] passage timings ${JSON.stringify(out.timings)}`);
    }
    times.sort((a, b) => a - b);
    console.log(
      `[versormt ${precision}] passage translate median ${times[2]!.toFixed(1)} ms (${times.map((t) => t.toFixed(0)).join(', ')})`,
    );
    translator.dispose();
    if (precision === 'f32') expect(same).toBe(m.cases.length);
  }
});
