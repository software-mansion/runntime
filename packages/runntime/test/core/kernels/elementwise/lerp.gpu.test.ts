import { describe, it } from 'vitest';
import { toArray } from '../../../../src/core/gpu/eval.ts';
import { lerp } from '../../../../src/core/graph/ops.ts';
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

describe('lerp kernel', () => {
  it.for(
    DTYPES.flatMap((dtype) =>
      [
        { name: 'odd sizes', rows: 37, cols: 53 },
        { name: 'one element', rows: 1, cols: 1 },
      ].map((c) => ({ ...c, dtype })),
    ),
  )('$name, $dtype', async ({ rows, cols, dtype }, ctx) => {
    if (dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const a = random(rows * cols, 1, dtype);
    const b = random(rows * cols, 2, dtype);
    const weight = random(cols, 3, dtype);
    const want = Float64Array.from(a, (v, i) => v + (b[i]! - v) * weight[i % cols]!);
    const y = lerp(put(a, rows, dtype), put(b, rows, dtype), put(weight, 1, dtype));
    expectClose(await toArray(y, ex), want, TOLERANCE[dtype]);
  });
});
