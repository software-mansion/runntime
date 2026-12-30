import { describe, it } from 'vitest';
import { toArray } from '../../../../src/core/gpu/eval.ts';
import { applyAttentionWeights, relativeAttentionWeights } from '../../../../src/core/graph/ops.ts';
import { matrix } from '../../../../src/core/graph/value.ts';
import { expectClose, gpu, randomF32, requireFeature, roundF16, upload } from '../../../gpu.ts';

const { root, ex } = await gpu();

type Dtype = 'f32' | 'f16';
const DTYPES: readonly Dtype[] = ['f32', 'f16'];

/** Random values as a buffer of `dtype` holds them. */
const random = (elems: number, seed: number, dtype: Dtype) =>
  dtype === 'f16' ? roundF16(randomF32(elems, seed)) : randomF32(elems, seed);

const put = (data: Float32Array, rows: number, dtype: Dtype) =>
  upload(root, data, { ...matrix(rows, data.length / rows), dtype });

/** f16 output adds 2^-11 relative. */
const TOLERANCE = { f32: { atol: 5e-6, rtol: 1e-5 }, f16: { atol: 1e-3, rtol: 2e-3 } };

describe('relativeAttentionWeights kernel', () => {
  // One route, a workgroup of 64 threads per (head, query). Q·K grows with
  // `gain`, up to scores where only an online softmax stays finite.
  it.for(
    DTYPES.flatMap((dtype) =>
      [
        { name: 'TinyASR stack 0', frames: 130, heads: 4, queryDim: 32, positionDim: 4 },
        { name: 'TinyASR stack 3', frames: 37, heads: 8, queryDim: 32, positionDim: 4 },
        { name: 'one frame', frames: 1, heads: 2, queryDim: 4, positionDim: 4 },
        { name: 'wide positions', frames: 64, heads: 1, queryDim: 8, positionDim: 12 },
        {
          name: 'scores past 88, where eˣ overflows',
          frames: 70,
          heads: 2,
          queryDim: 32,
          positionDim: 4,
          gain: 8,
        },
      ].map((c) => ({ gain: 1, ...c, dtype })),
    ),
  )('$name, $dtype', async (c, ctx) => {
    const { frames: T, heads: H, queryDim: Q, positionDim: P, gain, dtype } = c;
    if (dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const cols = H * (2 * Q + P);
    const x = random(T * cols, 1, dtype).map((v) => v * gain);
    const positions = random((2 * T - 1) * H * P, 2, dtype);
    // score = q·k + p·positions[key − query], then a softmax per row, in f64.
    const want = new Float64Array(H * T * T);
    for (let h = 0; h < H; h++) {
      for (let i = 0; i < T; i++) {
        const scores = Array.from({ length: T }, (_, j) => {
          let s = 0;
          for (let c = 0; c < Q; c++)
            s += x[i * cols + h * Q + c]! * x[j * cols + (H + h) * Q + c]!;
          for (let c = 0; c < P; c++) {
            const row = T - 1 + (j - i);
            s += x[i * cols + 2 * H * Q + h * P + c]! * positions[(row * H + h) * P + c]!;
          }
          return s;
        });
        const max = Math.max(...scores);
        const sum = scores.reduce((acc, s) => acc + Math.exp(s - max), 0);
        for (let j = 0; j < T; j++) want[(h * T + i) * T + j] = Math.exp(scores[j]! - max) / sum;
      }
    }
    const y = relativeAttentionWeights(put(x, T, dtype), put(positions, 2 * T - 1, dtype), c);
    // An f32 score near s is off by about 2^-22 · |s|, which eˢ turns into a
    // relative error.
    const tol = dtype === 'f16' ? TOLERANCE.f16 : { atol: 5e-6, rtol: 1e-5 * gain * gain };
    expectClose(await toArray(y, ex), want, tol);
  });
});

describe('applyAttentionWeights kernel', () => {
  it.for(
    DTYPES.flatMap((dtype) =>
      [
        { name: 'TinyASR stack 0', frames: 130, heads: 4, valueDim: 12 },
        { name: 'TinyASR stack 3', frames: 37, heads: 8, valueDim: 12 },
        { name: 'one frame, one head', frames: 1, heads: 1, valueDim: 4 },
      ].map((c) => ({ ...c, dtype })),
    ),
  )('$name, $dtype', async ({ frames: T, heads: H, valueDim: D, dtype }, ctx) => {
    if (dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const cols = H * D;
    // Rows that sum to about 1 / 2 in absolute value, as after a softmax.
    const weights = random(H * T * T, 1, dtype).map((v) => v / T);
    if (dtype === 'f16') weights.set(roundF16(weights));
    const v = random(T * cols, 2, dtype);
    const want = new Float64Array(T * cols);
    for (let i = 0; i < T; i++) {
      for (let c = 0; c < cols; c++) {
        const h = Math.floor(c / D);
        for (let j = 0; j < T; j++) {
          want[i * cols + c]! += weights[(h * T + i) * T + j]! * v[j * cols + c]!;
        }
      }
    }
    const y = applyAttentionWeights(put(weights, H * T, dtype), put(v, T, dtype));
    expectClose(await toArray(y, ex), want, TOLERANCE[dtype]);
  });
});
