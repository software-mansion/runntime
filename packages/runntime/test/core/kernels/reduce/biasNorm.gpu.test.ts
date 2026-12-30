import { describe, it } from 'vitest';
import { toArray } from '../../../../src/core/gpu/eval.ts';
import { biasNorm } from '../../../../src/core/graph/ops.ts';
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

describe('biasNorm kernel', () => {
  // One route; 64 threads share a row, so rows go past and under 64 words.
  it.for(
    DTYPES.flatMap((dtype) =>
      [
        { name: 'TinyASR stack 3', rows: 37, cols: 512 },
        { name: 'four columns', rows: 3, cols: 4 },
        { name: 'one row', rows: 1, cols: 192 },
        // Past 65535 workgroups the grid is 2-D.
        { name: '70000 rows', rows: 70000, cols: 4 },
      ].flatMap((c) => [
        { ...c, dtype, bypass: false },
        { ...c, dtype, bypass: true },
      ]),
    ),
  )('$name, $dtype, bypass $bypass', async ({ rows, cols, dtype, bypass }, ctx) => {
    if (dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const x = random(rows * cols, 1, dtype);
    const bias = random(cols, 2, dtype);
    const logScale = random(1, 3, dtype);
    const original = random(rows * cols, 4, dtype);
    const scale = random(cols, 5, dtype);
    const want = new Float64Array(rows * cols);
    for (let r = 0; r < rows; r++) {
      let sumSq = 0;
      for (let c = 0; c < cols; c++) sumSq += (x[r * cols + c]! - bias[c]!) ** 2;
      const gain = Math.exp(logScale[0]!) / Math.sqrt(sumSq / cols);
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        const y = x[i]! * gain;
        want[i] = bypass ? original[i]! + (y - original[i]!) * scale[c]! : y;
      }
    }
    const y = biasNorm(put(x, rows, dtype), put(bias, 1, dtype), put(logScale, 1, dtype), {
      bypass: bypass
        ? { original: put(original, rows, dtype), scale: put(scale, 1, dtype) }
        : undefined,
    });
    expectClose(await toArray(y, ex), want, TOLERANCE[dtype]);
  });
});
