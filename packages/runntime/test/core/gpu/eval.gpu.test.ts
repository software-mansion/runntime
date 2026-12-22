/** gpuExecutor's buffer lifetimes: intermediates go back to its pool, a warm
 *  graph allocates nothing, dispose() frees every buffer it made, and trim()
 *  drops what the last call did not use, and an eval that throws leaves
 *  nothing queued or held. And its submits in a warm-up, which wait for an
 *  async pipeline compile and keep their order. */
import tgpu from 'typegpu';
import { afterEach, describe, expect, it, onTestFinished, vi } from 'vitest';
import { setAsyncCompile, withAsyncCompile } from '../../../src/core/gpu/asyncCompile.ts';
import { tensor, writeF32 } from '../../../src/core/gpu/buffers.ts';
import { warmUp } from '../../../src/core/gpu/errorScopes.ts';
import {
  evalValues,
  gpuExecutor,
  toArray,
  type RunntimeExecutor,
} from '../../../src/core/gpu/eval.ts';
import {
  add,
  argmaxDot,
  conv1d,
  gatherRows,
  gatherRowsFrom,
  layerNorm,
  matmul,
  mul,
  sdpa,
  softmax,
  swigluChunk,
  tanh,
  writeRows,
} from '../../../src/core/graph/ops.ts';
import { matrix, type Value } from '../../../src/core/graph/value.ts';
import { ATTN_DECODE_CHUNK } from '../../../src/core/kernels/attention/attnDecode.ts';
import type { F32Buffer } from '../../../src/core/kernels/common.ts';
import {
  buffersSince,
  expectClose,
  gpu,
  liveBuffers,
  randomF32,
  repeated,
  requireFeature,
  upload,
} from '../../gpu.ts';
import { randomQuantWeight } from '../kernels/matmul/quantW.ts';

const { root } = await gpu();

/** Input rows and columns: small, since only buffer counts matter here. */
const ROWS = 8;
const COLS = 16;
/** Runs before the count must hold still: the first fills the pool. */
const WARM_RUNS = 3;
/** Runs after warm-up that must not allocate a single buffer. */
const STEADY_RUNS = 20;

interface Inputs {
  x: Value;
  /** [1, COLS], a norm weight. */
  w: Value;
  /** [COLS, COLS], a matmul weight. */
  m: Value;
  /** [ATTN_DECODE_CHUNK + 1, COLS], keys and values past the decode chunk. */
  cache: Value;
  /** [3, 1] f32 row indices, as gatherRowsFrom takes them. */
  idx: Value;
  /** [COLS, COLS] int4 words, a quantW weight, and its scales in groups of 4. */
  quant: { w: Value; scales: Value };
}

interface GraphCase {
  name: string;
  /** The lists below are for this feature's route. Without it, the case
   *  takes another route and leaves other buffers. */
  needs?: GPUFeatureName;
  build(inputs: Inputs): Value;
  /** Buffers a known leak, not fixed yet, leaves behind on every warm run. */
  leftPerRun?: string[];
  /** Buffers a known leak, not fixed yet, leaves behind after dispose. */
  leftOnDispose?: string[];
  /** Buffers a known leak, not fixed yet, leaves behind after a captured
   *  frame is disposed. */
  leftAfterCapture?: string[];
}

/** The 3-row gatherRows index list. */
const INDEX_LIST = '12 B, usage 140';

/** Attention with every key visible, q [T, COLS] against k and v
 *  [COLS, COLS]: one head over all COLS columns. */
const FULL_ATTENTION = {
  qHeads: 1,
  kvHeads: 1,
  headDim: COLS,
  windowLeft: Infinity,
  windowRight: Infinity,
};
/** The same over two heads of COLS / 2, a head size flash does not take. */
const TWO_HEAD_ATTENTION = { ...FULL_ATTENTION, qHeads: 2, kvHeads: 2, headDim: COLS / 2 };

const GRAPHS: GraphCase[] = [
  {
    name: 'an elementwise chain',
    build: ({ x }) => tanh(add(mul(x, x), 1)),
  },
  {
    name: 'layerNorm without a bias',
    build: ({ x, w }) => layerNorm(add(x, 1), w),
  },
  {
    name: 'softmax',
    build: ({ x }) => softmax(add(x, 1)),
  },
  {
    name: 'matmul',
    build: ({ x, m }) => tanh(matmul(x, m)),
  },
  {
    name: 'gatherRows',
    build: ({ x }) => gatherRows(add(x, 1), [3, 0, 3]),
    // gatherRows uploads its index list on every dispatch and never destroys it.
    leftPerRun: [INDEX_LIST],
    leftOnDispose: [INDEX_LIST],
    leftAfterCapture: [INDEX_LIST],
  },
  {
    name: 'flash attention',
    needs: 'subgroups',
    // flash: qLen > 1, subgroups, headDim % 16 == 0
    build: ({ x, m }) => sdpa(x, m, m, FULL_ATTENTION),
  },
  {
    name: 'rows split attention',
    needs: 'subgroups',
    // rowsSubgroupSplit: qLen > 1, f32, subgroups, headDim % 16 != 0
    build: ({ x, m }) => sdpa(x, m, m, TWO_HEAD_ATTENTION),
  },
  {
    name: 'decode attention',
    // decode: qLen == 1, keys seen <= ATTN_DECODE_CHUNK
    build: ({ w, m }) => sdpa(w, m, m, FULL_ATTENTION),
  },
  {
    name: 'decode split attention',
    // decodeSplit: qLen == 1, keys seen > ATTN_DECODE_CHUNK
    build: ({ w, cache }) => sdpa(w, cache, cache, FULL_ATTENTION),
  },
  {
    name: 'conv1d',
    build: ({ x, m }) => conv1d(x, m, { kernelSize: 1, stride: 1 }),
  },
  {
    name: 'swigluChunk',
    build: ({ x }) => swigluChunk(add(x, 1)),
  },
  {
    name: 'argmaxDot',
    build: ({ w, m }) => argmaxDot(m, w),
  },
  {
    name: 'argmaxDot on a quantW weight',
    build: ({ w, quant }) =>
      argmaxDot(quant.w, w, undefined, { scales: quant.scales, bits: 4, groupSize: 4 }),
  },
  {
    name: 'gatherRowsFrom',
    build: ({ x, idx }) => gatherRowsFrom(add(x, 1), idx),
  },
  {
    name: 'writeRows',
    // Writes into x in place, as a KV-cache append does, then reads it: a
    // released writeRows result would hand x's buffer to the pool.
    build: ({ x, w }) => tanh(writeRows(x, add(w, 1), 2)),
  },
];

function inputs(): Inputs {
  const weight = randomQuantWeight(
    root,
    { experts: 1, k: COLS, n: COLS, bits: 4, groupSize: 4 },
    4,
  );
  return {
    x: upload(root, randomF32(ROWS * COLS, 1), [ROWS, COLS]),
    w: upload(root, randomF32(COLS, 2), [1, COLS]),
    m: upload(root, randomF32(COLS * COLS, 3), [COLS, COLS]),
    cache: upload(root, randomF32((ATTN_DECODE_CHUNK + 1) * COLS, 4), [
      ATTN_DECODE_CHUNK + 1,
      COLS,
    ]),
    idx: upload(root, new Float32Array([3, 0, 3]), [3, 1]),
    quant: { w: weight.w, scales: upload(root, weight.scales, [COLS / 4, COLS]) },
  };
}

/** One eval, read back and handed to the pool, so only intermediates and
 *  executor state can be left over. */
async function run(ex: RunntimeExecutor, out: Value): Promise<void> {
  evalValues([out], ex);
  await ex.readback(out.buffer, out.shape);
  out.dispose();
}

describe.for(GRAPHS)('gpuExecutor with $name', (graph) => {
  it('allocates nothing once warm', async (ctx) => {
    if (graph.needs) requireFeature(ctx, root, graph.needs);
    const values = inputs();
    const ex = gpuExecutor(root);
    try {
      for (let i = 0; i < WARM_RUNS; i++) await run(ex, graph.build(values));
      const before = liveBuffers();
      for (let i = 0; i < STEADY_RUNS; i++) await run(ex, graph.build(values));
      expect(buffersSince(before)).toEqual(repeated(graph.leftPerRun ?? [], STEADY_RUNS));
    } finally {
      ex.dispose();
    }
  });

  it('frees every buffer it made on dispose', async (ctx) => {
    if (graph.needs) requireFeature(ctx, root, graph.needs);
    const values = inputs();
    // A throwaway executor first: pipelines and the readback staging buffer
    // belong to the root and outlive every executor.
    const first = gpuExecutor(root);
    await run(first, graph.build(values));
    first.dispose();

    const before = liveBuffers();
    const ex = gpuExecutor(root);
    await run(ex, graph.build(values));
    ex.dispose();
    expect(buffersSince(before)).toEqual(graph.leftOnDispose ?? []);
  });

  it('runs again after dispose', async () => {
    const values = inputs();
    const ex = gpuExecutor(root);
    try {
      await run(ex, graph.build(values));
      ex.dispose();
      await run(ex, graph.build(values));
    } finally {
      ex.dispose();
    }
  });

  it('runs again after a captured frame is disposed', async () => {
    const values = inputs();
    const ex = gpuExecutor(root);
    try {
      const { replay } = ex.captureFrame(() => {
        const out = graph.build(values);
        evalValues([out], ex);
        return out;
      });
      replay();
      ex.dispose();
      expect(replay).toThrow('replay after dispose()');
      await run(ex, graph.build(values));
    } finally {
      ex.dispose();
    }
  });

  it('frees a captured frame on dispose', async (ctx) => {
    if (graph.needs) requireFeature(ctx, root, graph.needs);
    const values = inputs();
    const first = gpuExecutor(root);
    await run(first, graph.build(values));
    first.dispose();

    const before = liveBuffers();
    const ex = gpuExecutor(root);
    const { targets, replay } = ex.captureFrame(() => {
      const out = graph.build(values);
      evalValues([out], ex);
      return out;
    });
    const read = ex.readbackOnSubmit(targets);
    replay();
    await read;
    ex.dispose();
    expect(buffersSince(before)).toEqual(graph.leftAfterCapture ?? []);
  });
});

const K = 8;
const a = randomF32(K * K, 2);
const b = randomF32(K * K, 3);

/** (x · a) · b in f64, x [rows, K]. */
function ref(x: Float32Array, rows: number): Float64Array {
  const mul = (l: ArrayLike<number>, r: ArrayLike<number>) => {
    const out = new Float64Array(rows * K);
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < K; j++) {
        let s = 0;
        for (let k = 0; k < K; k++) s += l[i * K + k]! * r[k * K + j]!;
        out[i * K + j] = s;
      }
    }
    return out;
  };
  return mul(mul(x, a), b);
}

/** (x · a) · b on the GPU. x · a is a pooled intermediate. */
function forward(x: Value): Value {
  return matmul(matmul(x, upload(root, a, matrix(K, K))), upload(root, b, matrix(K, K)));
}

function freshExecutor() {
  const ex = gpuExecutor(root);
  onTestFinished(() => ex.dispose());
  return ex;
}

describe('gpuExecutor trim', () => {
  // Each call trims after it, the way a model with varying input lengths
  // runs. A length unused by the previous call has had its buffers destroyed.
  it.for<{ name: string; lengths: number[] }>([
    { name: 'the same length again', lengths: [5, 5, 5] },
    { name: 'a new length, then the first again', lengths: [5, 9, 5] },
    { name: 'a new length every call', lengths: [3, 7, 12, 1, 20] },
  ])('$name', async ({ lengths }) => {
    const ex = freshExecutor();
    for (const [i, rows] of lengths.entries()) {
      const x = randomF32(rows * K, 10 + i);
      const got = await toArray(forward(upload(root, x, matrix(rows, K))), ex);
      ex.trim();
      expectClose(got, ref(x, rows));
    }
  });

  it('does nothing once captured, so the replay keeps its buffers', async () => {
    const ex = freshExecutor();
    const rows = 4;
    const x = upload(root, randomF32(rows * K, 20), matrix(rows, K));
    const { targets: y, replay } = ex.captureFrame(() => {
      const y = forward(x);
      evalValues([y], ex);
      return y;
    });
    // Two trims: the first keeps what the capture used, the second would
    // destroy the captured intermediate if trim ran on a captured executor.
    ex.trim();
    ex.trim();
    const next = randomF32(rows * K, 21);
    writeF32(root, x.buffer as F32Buffer, next);
    root.device.pushErrorScope('validation');
    const got = ex.readbackOnSubmit(y);
    replay();
    expect(await root.device.popErrorScope()).toBeNull();
    expectClose(await got, ref(next, rows));
  });
});

describe('dispose of a result', () => {
  const data = new Float32Array([1, 2, 3, 4]);

  it('hands the buffer back to the executor that ran it', async () => {
    const [ex, other] = [freshExecutor(), freshExecutor()];
    const x = upload(root, data, [2, 2]);
    const y = add(x, 1);
    evalValues([y], ex);
    const { buffer } = y;
    y.dispose();
    const [z, w] = [mul(x, 3), mul(x, 2)];
    evalValues([w], other);
    expect(w.buffer).not.toBe(buffer);
    expectClose(await toArray(z, ex), [3, 6, 9, 12]);
    expect(z.buffer).toBe(buffer);
  });

  it('does nothing to an executor disposed before it, which runs again', async () => {
    const ex = freshExecutor();
    const x = upload(root, data, [2, 2]);
    const y = add(x, 1);
    evalValues([y], ex);
    ex.dispose();
    y.dispose();
    expectClose(await toArray(add(x, 2), ex), [3, 4, 5, 6]);
  });

  it('rejects a toArray of it', async () => {
    const ex = freshExecutor();
    const y = add(upload(root, data, [2, 2]), 1);
    await toArray(y, ex);
    y.dispose();
    await expect(toArray(y, ex)).rejects.toThrow(/the Value was disposed/);
  });

  it('leaves the replays of a captured target and the executor working', async () => {
    const before = liveBuffers();
    const ex = freshExecutor();
    const x = tensor(root, data, [2, 2]);
    const { targets, replay } = ex.captureFrame(() => {
      const y = add(x, 1);
      evalValues([y], ex);
      return y;
    });
    const { buffer, shape } = targets;
    targets.dispose();
    ex.trim();
    writeF32(root, x.buffer as F32Buffer, new Float32Array([5, 6, 7, 8]));
    replay();
    expectClose(await ex.readback(buffer, shape), [6, 7, 8, 9]);
    ex.dispose();
    expectClose(await toArray(mul(x, 2), ex), [10, 12, 14, 16]);
    ex.dispose();
    x.dispose();
    expect(buffersSince(before)).toEqual([]);
  });
});

describe('gpuExecutor after an eval that throws', () => {
  it('runs the next eval and holds no extra buffer', async () => {
    const ex = freshExecutor();
    const rows = 4;
    const data = randomF32(rows * K, 30);
    const x = upload(root, data, matrix(rows, K));
    const weights = [upload(root, a, matrix(K, K)), upload(root, b, matrix(K, K))] as const;
    const wide = upload(root, randomF32(K * 4 * K, 31), matrix(K, 4 * K));
    const run = async () => {
      const y = matmul(matmul(x, weights[0]), weights[1]);
      const got = await toArray(y, ex);
      y.dispose();
      return got;
    };
    for (let i = 0; i < WARM_RUNS; i++) await run();
    const before = liveBuffers();

    // A limit between the [rows, K] intermediate and the [rows, 4K] output:
    // the eval throws with the first matmul queued and its output acquired.
    const limits = new Proxy(root.device.limits, {
      get: (target, key) =>
        key === 'maxStorageBufferBindingSize' ? rows * K * 8 : Reflect.get(target, key, target),
    });
    Object.defineProperty(root.device, 'limits', { value: limits, configurable: true });
    onTestFinished(() => void Reflect.deleteProperty(root.device, 'limits'));
    const input = tensor(root, data, matrix(rows, K));
    expect(() => evalValues([matmul(matmul(input, weights[0]), wide)], ex)).toThrow(
      'maxStorageBufferBindingSize',
    );
    Reflect.deleteProperty(root.device, 'limits');

    // A dispatch still queued would read the destroyed input on the next
    // submit, and TypeGPU throws on a destroyed buffer.
    input.dispose();
    expectClose(await run(), ref(data, rows));
    expect(buffersSince(before)).toEqual([]);
  });
});

describe('gpuExecutor in a warm-up', () => {
  afterEach(() => setAsyncCompile(true));

  /** [[1, 2], [3, 4]] times [[5, 6], [7, 8]]. */
  const PRODUCT = [19, 22, 43, 50];

  /** A device of its own, so no pipeline is compiled yet, with the two
   *  inputs of PRODUCT and a spy on each way a pipeline can compile. */
  async function freshDevice() {
    const root = await tgpu.init({ device: { optionalFeatures: ['subgroups', 'shader-f16'] } });
    onTestFinished(() => root.destroy());
    return {
      root,
      device: root.device,
      ex: gpuExecutor(root),
      a: tensor(root, new Float32Array([1, 2, 3, 4]), [2, 2]),
      b: tensor(root, new Float32Array([5, 6, 7, 8]), [2, 2]),
      blocking: vi.spyOn(root.device, 'createComputePipeline'),
      async: vi.spyOn(root.device, 'createComputePipelineAsync'),
    };
  }

  it('compiles without blocking in warmUp()', async () => {
    const { device, ex, a, b, blocking, async } = await freshDevice();
    const got = await warmUp(device, () => toArray(matmul(a, b), ex));
    expectClose(got, PRODUCT);
    expect(async).toHaveBeenCalledTimes(1);
    expect(blocking).not.toHaveBeenCalled();
  });

  it('compiles on first use outside a warm-up', async () => {
    const { ex, a, b, blocking, async } = await freshDevice();
    expectClose(await toArray(matmul(a, b), ex), PRODUCT);
    expect(blocking).toHaveBeenCalledTimes(1);
    expect(async).not.toHaveBeenCalled();
  });

  it('compiles on first use in a warm-up after setAsyncCompile(false)', async () => {
    setAsyncCompile(false);
    const { device, ex, a, b, blocking, async } = await freshDevice();
    expectClose(await warmUp(device, () => toArray(matmul(a, b), ex)), PRODUCT);
    expect(blocking).toHaveBeenCalledTimes(1);
    expect(async).not.toHaveBeenCalled();
  });

  it('runs two submits in order, the second reading the first', async () => {
    const { device, ex, a, b, blocking } = await freshDevice();
    await withAsyncCompile(device, async () => {
      const y = matmul(a, b);
      evalValues([y], ex);
      // mul is a pipeline the first submit did not compile.
      const squares = mul(y, y);
      evalValues([squares], ex);
      expectClose(
        await ex.readback(squares.buffer, squares.shape),
        PRODUCT.map((v) => v * v),
      );
      expectClose(await ex.readback(y.buffer, y.shape), PRODUCT);
    });
    expect(blocking).not.toHaveBeenCalled();
  });

  it('runs a submit whose pipeline is compiled after an earlier one that is still compiling', async () => {
    const { device, ex, a, b, blocking, async } = await freshDevice();
    await warmUp(device, () => toArray(mul(a, a), ex));
    expect(async).toHaveBeenCalledTimes(1);
    await withAsyncCompile(device, async () => {
      const y = matmul(a, b);
      evalValues([y], ex);
      // mul is compiled, so nothing but the first submit holds this one back.
      const squares = mul(y, y);
      evalValues([squares], ex);
      expectClose(
        await ex.readback(squares.buffer, squares.shape),
        PRODUCT.map((v) => v * v),
      );
    });
    // matmul only: the second submit compiled nothing.
    expect(async).toHaveBeenCalledTimes(2);
    expect(blocking).not.toHaveBeenCalled();
  });

  it('replays a frame captured in a warm-up once its pipelines compiled', async () => {
    const { device, ex, a, b, blocking } = await freshDevice();
    const { targets: y, replay } = withAsyncCompile(device, () =>
      ex.captureFrame(() => {
        const y = matmul(a, b);
        evalValues([y], ex);
        return y;
      }),
    );
    // Outside the warm-up, and the capture's pipeline is still compiling.
    const got = ex.readbackOnSubmit(y);
    replay();
    expectClose(await got, PRODUCT);
    expect(blocking).not.toHaveBeenCalled();
  });

  it('encodes a replay once ready, captured while another warm-up compiles its pipeline', async () => {
    const { root, device, ex, a, b, blocking } = await freshDevice();
    const other = gpuExecutor(root);
    const warming = warmUp(device, () => toArray(matmul(a, b), other));
    const cap = ex.captureFrame(() => {
      const y = matmul(a, b);
      evalValues([y], ex);
      return y;
    });
    // Before this, encodeReplay() throws: matmul is still compiling.
    await cap.ready;
    const encoder = device.createCommandEncoder();
    cap.encodeReplay(encoder);
    device.queue.submit([encoder.finish()]);
    expectClose(await ex.readback(cap.targets.buffer, cap.targets.shape), PRODUCT);
    expectClose(await warming, PRODUCT);
    expect(blocking).not.toHaveBeenCalled();
  });

  // Each disposes a Value while the submit that uses it still waits for
  // matmul to compile.
  it('reads a result disposed right after toArray()', async () => {
    const { device, ex, a, b } = await freshDevice();
    await withAsyncCompile(device, async () => {
      const y = matmul(a, b);
      const got = toArray(y, ex);
      y.dispose();
      expectClose(await got, PRODUCT);
    });
  });

  it('destroys a disposed tensor() input once the eval that reads it has run', async () => {
    const { root, device, ex, a, b } = await freshDevice();
    const buffer = root.unwrap(a.buffer);
    await withAsyncCompile(device, async () => {
      const y = matmul(a, b);
      evalValues([y], ex);
      a.dispose();
      expect(liveBuffers()).toContain(buffer);
      expectClose(await toArray(y, ex), PRODUCT);
    });
    expect(liveBuffers()).not.toContain(buffer);
  });

  it('keeps a disposed result for the eval of another executor that reads it', async () => {
    const { root, device, ex, a, b } = await freshDevice();
    const other = gpuExecutor(root);
    const x = mul(a, 1);
    evalValues([x], ex);
    const got = withAsyncCompile(device, () => toArray(matmul(x, b), other));
    x.dispose();
    // Runs at once, and must not write into the buffer of x.
    evalValues([mul(a, 0)], ex);
    expectClose(await got, PRODUCT);
  });

  it('rejects with EXECUTION_FAILED when a pipeline does not compile, then runs again', async () => {
    const { device, ex, a, b, async } = await freshDevice();
    async.mockRejectedValueOnce(new Error('bad shader'));
    await expect(warmUp(device, () => toArray(matmul(a, b), ex))).rejects.toMatchObject({
      name: 'RunntimeError',
      code: 'EXECUTION_FAILED',
      message: 'GPU error during pipeline compile: bad shader',
    });
    expectClose(await toArray(matmul(a, b), ex), PRODUCT);
  });
});
