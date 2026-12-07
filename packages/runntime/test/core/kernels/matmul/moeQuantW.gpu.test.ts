import { describe, it, onTestFinished } from 'vitest';
import { uploadU32 } from '../../../../src/core/gpu/buffers.ts';
import { toArray } from '../../../../src/core/gpu/eval.ts';
import { moeDown, moeUp, type QuantExpertWeight } from '../../../../src/core/graph/ops.ts';
import { materialized } from '../../../../src/core/graph/value.ts';
import { MAX_WORKGROUPS_PER_DIM } from '../../../../src/core/kernels/common.ts';
import { MOE_SLOTS } from '../../../../src/core/kernels/matmul/moeQuantW.ts';
import { expectClose, gpu, randomF32, upload } from '../../../gpu.ts';

const { root, ex } = await gpu();

/** gpt-oss SwiGLU from its definition: g·σ(1.702·g)·(l + 1), g = min(glu, 7),
 *  l = clamp(lin, ±7). */
function clampedSwiglu(glu: number, lin: number): number {
  const g = Math.min(glu, 7);
  const l = Math.min(Math.max(lin, -7), 7);
  return (g / (1 + Math.exp(-1.702 * g))) * (l + 1);
}

interface Shape {
  tokens: number;
  k: number;
  n: number;
  experts: number;
  bits: 4 | 8;
  groupSize: number;
  /** The experts the route cycles through. Default: all of them. */
  expertIds?: readonly number[];
}

/** topk's packed [T, 8] output: 4 expert ids, then 4 gate weights summing
 *  to 1. Ids cycle through the experts and repeat when there are fewer than 4.
 *  Gates rotate per token, so reading another token's gates fails. */
function routeFor({ tokens, experts, expertIds }: Shape): Float32Array {
  const route = new Float32Array(tokens * 2 * MOE_SLOTS);
  for (let t = 0; t < tokens; t++) {
    for (let s = 0; s < MOE_SLOTS; s++) {
      const id = t * 3 + s * 5;
      route[t * 2 * MOE_SLOTS + s] = expertIds ? expertIds[id % expertIds.length]! : id % experts;
      route[t * 2 * MOE_SLOTS + MOE_SLOTS + s] = [0.4, 0.3, 0.2, 0.1][(s + t) % MOE_SLOTS]!;
    }
  }
  return route;
}

/** One routed layer of `cols` columns, as the kernels read it and as
 *  `runntime quantize` writes it. */
interface ExpertLayer {
  layer: QuantExpertWeight;
  cols: number;
  /** [E·K, cols], row-major. */
  ints: Int8Array;
  /** The file's [E·K, cols / groupSize]: one scale per group of columns of
   *  a row. */
  fileScales: Float32Array;
  bias: Float32Array;
}

/** Ints over the full signed range of `bits` and positive scales. `layer`
 *  holds them the way the kernels read them, written from the layout's
 *  description: the ints row-major at `bits` each, lowest bits first, and the
 *  scales [E·cols/groupSize, K]. */
function expertLayer(s: Shape, cols: number, seed: number): ExpertLayer {
  const rows = s.experts * s.k;
  const groups = cols / s.groupSize;
  const half = 2 ** (s.bits - 1);
  const ints = new Int8Array(rows * cols);
  const words = new Uint32Array((rows * cols * s.bits) / 32);
  // xorshift32: the real-shape cases draw 10^8 ints.
  let state = seed * 0x9e3779b9 + 1;
  for (let i = 0; i < ints.length; i++) {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    const int = (state & (2 * half - 1)) - half;
    ints[i] = int;
    const bit = i * s.bits;
    words[bit >> 5] = words[bit >> 5]! | ((int & (2 * half - 1)) << (bit & 31));
  }
  const fileScales = randomF32(rows * groups, seed + 1).map((v) => (Math.abs(v) + 0.1) / half);
  const scales = new Float32Array(rows * groups);
  for (let r = 0; r < rows; r++) {
    const expert = Math.floor(r / s.k);
    for (let g = 0; g < groups; g++) {
      scales[(expert * groups + g) * s.k + (r % s.k)] = fileScales[r * groups + g]!;
    }
  }
  const buffer = uploadU32(root, words);
  onTestFinished(() => buffer.destroy());
  const bias = randomF32(s.experts * cols, seed + 2);
  const layer = {
    w: materialized({ elems: words.length, dtype: 'quantW', dims: [rows, cols] }, buffer),
    scales: upload(root, scales, [s.experts * groups, s.k]),
    bias: upload(root, bias, [s.experts, cols]),
  };
  return { layer, cols, ints, fileScales, bias };
}

/** x[row] · W[e] + bias[e] for every column of the layer, in f64, with
 *  W[e][j][c] = int · the scale of its group, the quantizer's formula. */
function project(x: ArrayLike<number>, row: number, l: ExpertLayer, e: number, s: Shape) {
  const groups = l.cols / s.groupSize;
  return Array.from({ length: l.cols }, (_, c) => {
    let sum: number = l.bias[e * l.cols + c]!;
    for (let j = 0; j < s.k; j++) {
      const r = e * s.k + j;
      const scale = l.fileScales[r * groups + Math.floor(c / s.groupSize)]!;
      sum += x[row * s.k + j]! * l.ints[r * l.cols + c]! * scale;
    }
    return sum;
  });
}

async function checkMoeUp(s: Shape) {
  const x = randomF32(s.tokens * s.k, 1);
  const route = routeFor(s);
  // glu in columns [0, N), lin in [N, 2N).
  const gateUp = expertLayer(s, 2 * s.n, 10);
  const got = await toArray(
    moeUp(
      upload(root, x, [s.tokens, s.k]),
      upload(root, route, [s.tokens, 2 * MOE_SLOTS]),
      gateUp.layer,
      s,
    ),
    ex,
  );
  const want = new Float64Array(s.tokens * MOE_SLOTS * 2 * s.n);
  for (let t = 0; t < s.tokens; t++) {
    for (let slot = 0; slot < MOE_SLOTS; slot++) {
      const y = project(x, t, gateUp, route[t * 2 * MOE_SLOTS + slot]!, s);
      want.set(y, (t * MOE_SLOTS + slot) * 2 * s.n);
    }
  }
  expectClose(got, want, { atol: 1e-5 * s.k, rtol: 1e-4 });
}

async function checkMoeDown(s: Shape) {
  // moeUp's glu and lin, scaled so some pass the ±7 clamps.
  const gluLin = randomF32(s.tokens * MOE_SLOTS * 2 * s.k, 1).map((v) => 10 * v);
  const act = new Float64Array(s.tokens * MOE_SLOTS * s.k);
  for (let row = 0; row < s.tokens * MOE_SLOTS; row++) {
    for (let j = 0; j < s.k; j++) {
      act[row * s.k + j] = clampedSwiglu(
        gluLin[row * 2 * s.k + j]!,
        gluLin[row * 2 * s.k + s.k + j]!,
      );
    }
  }
  const route = routeFor(s);
  const down = expertLayer(s, s.n, 30);
  const residual = randomF32(s.tokens * s.n, 4);
  const got = await toArray(
    moeDown(
      upload(root, gluLin, [s.tokens * MOE_SLOTS, 2 * s.k]),
      upload(root, route, [s.tokens, 2 * MOE_SLOTS]),
      down.layer,
      upload(root, residual, [s.tokens, s.n]),
      s,
    ),
    ex,
  );
  const want = Float64Array.from(residual);
  for (let t = 0; t < s.tokens; t++) {
    for (let slot = 0; slot < MOE_SLOTS; slot++) {
      const e = route[t * 2 * MOE_SLOTS + slot]!;
      const gate = route[t * 2 * MOE_SLOTS + MOE_SLOTS + slot]!;
      const y = project(act, t * MOE_SLOTS + slot, down, e, s);
      for (let c = 0; c < s.n; c++) want[t * s.n + c] = want[t * s.n + c]! + gate * y[c]!;
    }
  }
  expectClose(got, want, { atol: 1e-5 * s.k, rtol: 1e-4 });
}

describe('moeQuantW kernels', () => {
  // One route each: a workgroup computes 32 units of 4 columns for one row,
  // with 8 lanes splitting K. bits, groupSize and the weight's columns are
  // pipeline config.
  const SHAPES = ([8, 4] as const).flatMap((bits) =>
    [
      { name: 'one unit, one expert', tokens: 1, k: 4, n: 8, experts: 1, groupSize: 4 },
      // 34 units for moeDown, 68 for moeUp's glu and lin: the last workgroup
      // uses 2 or 4 of its 32
      { name: 'two units past a workgroup', tokens: 3, k: 16, n: 136, experts: 4, groupSize: 8 },
      // 9 chunks of 4 rows: one lane takes two, the rest one
      { name: 'one K chunk past the lanes', tokens: 2, k: 36, n: 8, experts: 3, groupSize: 4 },
      { name: 'one group per N columns', tokens: 2, k: 64, n: 72, experts: 5, groupSize: 72 },
      { name: 'more experts than slots', tokens: 5, k: 32, n: 16, experts: 8, groupSize: 16 },
    ].map((c) => ({ bits, ...c })),
  );
  it.for(SHAPES)('moeUp int$bits $name: T $tokens, K $k, N $n, E $experts', (c) => checkMoeUp(c));
  it.for(SHAPES)('moeDown int$bits $name: T $tokens, K $k, N $n, E $experts', (c) =>
    checkMoeDown(c),
  );

  // Columns 16 to 31 of the 48 are one group: the last glu and the first lin.
  it('moeUp with a scale group across the glu and lin halves', async () => {
    await checkMoeUp({ tokens: 2, k: 8, n: 24, experts: 2, bits: 8, groupSize: 16 });
  });

  // moeDown activates its inputs 256 chunks of 4 at a time: K = 1040 takes two.
  it('moeDown with K past one chunk of activations', async () => {
    await checkMoeDown({ tokens: 2, k: 1040, n: 8, experts: 2, bits: 8, groupSize: 4 });
  });

  // The grid is at most 65535 rows high; past it each workgroup loops.
  it('moeUp past 65535 rows of (token, slot)', async () => {
    const tokens = Math.ceil(MAX_WORKGROUPS_PER_DIM / MOE_SLOTS) + 1;
    await checkMoeUp({ tokens, k: 4, n: 8, experts: 2, bits: 8, groupSize: 4 });
  });

  it('moeDown past 65535 tokens', async () => {
    await checkMoeDown({
      tokens: MAX_WORKGROUPS_PER_DIM + 2,
      k: 4,
      n: 8,
      experts: 2,
      bits: 8,
      groupSize: 4,
    });
  });

  // The privacy filter's size: gate_up_proj is 2^26.6 int8 values, past 2^24
  // words, and the route reaches the last expert.
  const REAL = { tokens: 3, k: 640, n: 640, experts: 128, groupSize: 128, expertIds: [0, 82, 127] };
  it.for([8, 4] as const)('moeUp int%i at the privacy filter size', (bits) =>
    checkMoeUp({ ...REAL, bits }),
  );
  it.for([8, 4] as const)('moeDown int%i at the privacy filter size', (bits) =>
    checkMoeDown({ ...REAL, bits }),
  );
});
