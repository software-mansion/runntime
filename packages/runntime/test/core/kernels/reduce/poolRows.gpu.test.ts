import { describe, it } from 'vitest';
import { toArray } from '../../../../src/core/gpu/eval.ts';
import { poolRows } from '../../../../src/core/graph/ops.ts';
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

describe('poolRows kernel', () => {
  it.for(
    DTYPES.flatMap((dtype) =>
      [
        { name: 'whole runs', rows: 64, cols: 384, run: 4 },
        { name: 'a last run one row short', rows: 63, cols: 192, run: 8 },
        { name: 'a last run of one row', rows: 9, cols: 5, run: 2 },
        { name: 'fewer rows than a run', rows: 3, cols: 7, run: 8 },
        { name: 'runs of one row', rows: 5, cols: 4, run: 1 },
      ].map((c) => ({ ...c, dtype })),
    ),
  )('$name, $dtype', async ({ rows, cols, run, dtype }, ctx) => {
    if (dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const x = random(rows * cols, 1, dtype);
    const weights = random(run, 2, dtype);
    const rowsOut = Math.ceil(rows / run);
    const want = new Float64Array(rowsOut * cols);
    for (let i = 0; i < rowsOut; i++) {
      for (let c = 0; c < cols; c++) {
        for (let r = 0; r < run; r++) {
          want[i * cols + c]! += weights[r]! * x[Math.min(i * run + r, rows - 1) * cols + c]!;
        }
      }
    }
    const y = poolRows(put(x, rows, dtype), put(weights, 1, dtype));
    expectClose(await toArray(y, ex), want, TOLERANCE[dtype]);
  });
});
