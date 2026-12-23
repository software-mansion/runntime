import { describe, expect, it } from 'vitest';
import { evalValues, toArray } from '../../../../src/core/gpu/eval.ts';
import { argmaxDot } from '../../../../src/core/graph/ops.ts';
import { matrix } from '../../../../src/core/graph/value.ts';
import { ARGMAX_SPLIT } from '../../../../src/core/kernels/matmul/argmaxDot.ts';
import { gpu, randomF32, requireFeature, roundF16, upload } from '../../../gpu.ts';
import { quantWeight, randomQuantWeight } from './quantW.ts';

const { root, ex } = await gpu();

/** Rows a workgroup scans per step. */
const ROWS_PER_STEP = 32;

/** Random w [rows, cols] and x [1, cols] with row `winner` set to sign(x), so
 *  its dot, Σ|x|, beats every other row by a margin no rounding can close. */
function planted(rows: number, cols: number, winner: number, dtype: 'f32' | 'f16') {
  const round = dtype === 'f16' ? roundF16 : (v: Float32Array) => v;
  const x = round(randomF32(cols, 1).map((v) => v + (v >= 0 ? 0.5 : -0.5)));
  // Scaled down so a random row's dot stays well under Σ|x| ≥ cols / 2.
  const w = round(randomF32(rows * cols, 2).map((v) => 0.1 * v));
  for (let j = 0; j < cols; j++) w[winner * cols + j] = Math.sign(x[j]!);
  return { w, x };
}

async function checkArgmax(rows: number, cols: number, winner: number, dtype: 'f32' | 'f16') {
  const { w, x } = planted(rows, cols, winner, dtype);
  const meta = (r: number) => ({ ...matrix(r, cols), dtype });
  const got = await toArray(argmaxDot(upload(root, w, meta(rows)), upload(root, x, meta(1))), ex);
  expect(Array.from(got)).toEqual([winner]);
}

describe('argmaxDot kernel', () => {
  // One route: ARGMAX_SPLIT workgroups stride the rows ROWS_PER_STEP at a
  // time, 8 threads share a row's columns, and a second dispatch reduces the
  // partials.
  const STEP = ROWS_PER_STEP * ARGMAX_SPLIT;
  it.for(
    (['f32', 'f16'] as const).flatMap((dtype) =>
      [
        { name: 'a single row', rows: 1, cols: 7, winner: 0 },
        { name: 'one column', rows: 50, cols: 1, winner: 17 },
        { name: 'fewer columns than threads per row', rows: 40, cols: 5, winner: 39 },
        { name: 'one row past a step', rows: ROWS_PER_STEP + 1, cols: 9, winner: ROWS_PER_STEP },
        { name: 'the last row of the first pass', rows: STEP, cols: 16, winner: STEP - 1 },
        { name: 'one row past the first pass', rows: STEP + 1, cols: 16, winner: STEP },
        { name: 'a vocabulary', rows: 50257, cols: 64, winner: 31337 },
        { name: 'the first row of a vocabulary', rows: 50257, cols: 64, winner: 0 },
      ].map((c) => ({ dtype, ...c })),
    ),
  )('$dtype $name: [$rows, $cols], row $winner wins', async (c, ctx) => {
    if (c.dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    await checkArgmax(c.rows, c.cols, c.winner, c.dtype);
  });

  // Ties go to the lowest row, as torch.argmax does: within a step, across
  // steps of one workgroup, and across workgroups. The last two put the lower
  // row after the higher one in the reduce order, so only the index compare
  // can pick it: row STEP sits in thread row 0 and workgroup 0, row 1 in
  // thread row 1, row 40 in workgroup 1.
  it.each([
    { name: 'in one step', rows: 20, tied: [3, 7] },
    { name: 'across steps of one workgroup', rows: 3 * STEP, tied: [2 * STEP + 5, 5] },
    { name: 'across workgroups', rows: STEP, tied: [STEP - 1, 40] },
    { name: 'with the lower row reduced later in a workgroup', rows: STEP + 1, tied: [STEP, 1] },
    {
      name: 'with the lower row reduced later across workgroups',
      rows: STEP + 1,
      tied: [STEP, 40],
    },
    { name: 'every row', rows: 100, tied: Array.from({ length: 100 }, (_, i) => 99 - i) },
  ])('breaks a tie $name toward the lowest row', async ({ rows, tied }) => {
    const cols = 8;
    const w = new Float32Array(rows * cols);
    const x = new Float32Array(cols).fill(1);
    for (const r of tied) w.fill(1, r * cols, (r + 1) * cols);
    const got = await toArray(
      argmaxDot(upload(root, w, [rows, cols]), upload(root, x, [1, cols])),
      ex,
    );
    expect(Array.from(got)).toEqual([Math.min(...tied)]);
  });

  // hasBias: a bias input adds to each row's dot before the argmax. Row
  // `second` is planted at half the winner's dot, so suppressing the winner
  // hands it the pick by a margin no rounding closes.
  it.for(
    (['f32', 'f16'] as const).flatMap((dtype) =>
      [
        { name: 'suppressing the winner', rows: 50257, at: 31337, by: -1e30, want: 'second' },
        { name: 'suppressing row 0', rows: 300, winner: 0, at: 0, by: -Infinity, want: 'second' },
        { name: 'lifting a row', rows: 50257, at: 12, by: 1e6, want: 12 },
        { name: 'a zero bias', rows: 300, at: 31, by: 0, want: 'winner' },
      ].map((c) => ({ dtype, winner: 31337 % c.rows, second: 7, ...c })),
    ),
  )('$dtype bias, $name', async (c, ctx) => {
    if (c.dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const cols = 64;
    const { w, x } = planted(c.rows, cols, c.winner, c.dtype);
    for (let j = 0; j < cols; j++) w[c.second * cols + j] = Math.sign(x[j]!) / 2;
    const bias = new Float32Array(c.rows);
    bias[c.at] = c.by;
    const meta = (r: number) => ({ ...matrix(r, cols), dtype: c.dtype });
    const got = await toArray(
      argmaxDot(
        upload(root, w, meta(c.rows)),
        upload(root, x, meta(1)),
        upload(root, bias, [c.rows, 1]),
      ),
      ex,
    );
    const want = c.want === 'second' ? c.second : c.want === 'winner' ? c.winner : c.want;
    expect(Array.from(got)).toEqual([want]);
  });

  it('refuses a bias of another length', () => {
    const w = upload(root, new Float32Array(12), [3, 4]);
    const x = upload(root, new Float32Array(4), [1, 4]);
    const bias = upload(root, new Float32Array(4), [4, 1]);
    expect(() => argmaxDot(w, x, bias)).toThrow(/bias must be f32 \[3\], got f32 \[4\]/);
  });

  // The partials scratch is shared, so two calls in one submit must each
  // reduce their own.
  it('two calls in one submit', async () => {
    const a = planted(300, 8, 123, 'f32');
    const b = planted(300, 8, 7, 'f32');
    const call = ({ w, x }: { w: Float32Array; x: Float32Array }) =>
      argmaxDot(upload(root, w, [300, 8]), upload(root, x, [1, 8]));
    const [ia, ib] = [call(a), call(b)];
    evalValues([ia, ib], ex);
    expect(Array.from(await toArray(ia, ex))).toEqual([123]);
    expect(Array.from(await toArray(ib, ex))).toEqual([7]);
  });

  it('rejects an empty input with an INVALID_ARGUMENT', () => {
    expect(() => upload(root, new Float32Array(0), [0, 4])).toThrow(
      expect.objectContaining({ code: 'INVALID_ARGUMENT' }),
    );
  });

  it.each([
    { name: 'x of more than one row', xRows: 2, xCols: 4, err: /x must be a single row, got 2/ },
    { name: 'x of another width', xRows: 1, xCols: 5, err: /x cols 5 != w cols 4/ },
  ])('refuses $name', ({ xRows, xCols, err }) => {
    const w = upload(root, new Float32Array(12), [3, 4]);
    const x = upload(root, new Float32Array(xRows * xCols), [xRows, xCols]);
    expect(() => argmaxDot(w, x)).toThrow(err);
  });

  it('refuses x in another dtype than w', (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const w = upload(root, new Float32Array(12), [3, 4]);
    const x = upload(root, new Float32Array(4), { ...matrix(1, 4), dtype: 'f16' });
    expect(() => argmaxDot(w, x)).toThrow(/w dtype f32 must match x's f16/);
  });
});

/** Columns the workgroups of the quantW route cover in one pass: ARGMAX_SPLIT
 *  workgroups of 8 units of 4 columns. */
const QUANT_PASS = ARGMAX_SPLIT * 8 * 4;

describe('argmaxDot kernel, quantW weight', () => {
  // One route: the one-row quantized matmul kernel with ARGMAX_SPLIT
  // workgroups striding the 4-column units, each keeping its best column, and
  // the float route's reduce.
  const CASES = [
    { name: 'one tile', k: 4, n: 8, groupSize: 4 },
    { name: 'K not a multiple of 8', k: 12, n: 24, groupSize: 12 },
    { name: 'one unit pair', k: 32, n: 8, groupSize: 32 },
    { name: 'groups of 4', k: 16, n: 40, groupSize: 4 },
    { name: 'a workgroup with units left empty', k: 64, n: 40, groupSize: 32 },
    { name: 'the last column of the first pass', k: 32, n: QUANT_PASS, groupSize: 32 },
    { name: 'one unit pair past the first pass', k: 32, n: QUANT_PASS + 8, groupSize: 32 },
    { name: 'a vocabulary', k: 64, n: 50264, groupSize: 32 },
    { name: 'a vocabulary with one scale group', k: 1024, n: 32768, groupSize: 1024 },
    { name: 'a weight past 2^24 values', k: 1024, n: 32768, groupSize: 32 },
  ];
  it.for(
    (['f32', 'f16'] as const).flatMap((dtype) =>
      ([4, 8] as const).flatMap((bits) => CASES.map((c) => ({ dtype, bits, ...c }))),
    ),
  )('$dtype int$bits $name: [$k, $n], groupSize $groupSize', async (c, ctx) => {
    if (c.dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const { k, n, bits, groupSize } = c;
    const weight = randomQuantWeight(root, { experts: 1, k, n, bits, groupSize }, 5);
    const x = roundF16(randomF32(k, 6));
    // x · w per column in f64, from the dequantized values.
    const dots = Float64Array.from({ length: n }, (_, col) =>
      x.reduce((sum, v, row) => sum + v * weight.dequant[row * n + col]!, 0),
    );
    const want = dots.indexOf(Math.max(...dots));
    // The inputs leave the winner ahead by more than f32 sums can close.
    const second = Math.max(...dots.filter((_, col) => col !== want));
    expect(dots[want]! - second).toBeGreaterThan(1e-4 * Math.abs(dots[want]!));

    const got = await toArray(
      argmaxDot(weight.w, upload(root, x, { ...matrix(1, k), dtype: c.dtype }), undefined, {
        scales: upload(root, weight.scales, [k / groupSize, n]),
        bits,
        groupSize,
      }),
      ex,
    );
    expect(Array.from(got)).toEqual([want]);
  });

  // Ties go to the lowest column: within a unit, across the lanes of a
  // workgroup, across its passes and across workgroups. Column 4 is in lane
  // 1 of workgroup 0, column 32 in workgroup 1.
  it.each([
    { name: 'in one unit', n: 16, tied: [3, 1] },
    { name: 'across lanes of a workgroup', n: 64, tied: [4, 9] },
    { name: 'across passes of a workgroup', n: 2 * QUANT_PASS, tied: [QUANT_PASS + 4, 9] },
    { name: 'across passes of a lane', n: 2 * QUANT_PASS, tied: [QUANT_PASS + 4, 4] },
    { name: 'across workgroups', n: 64, tied: [32, 5] },
    {
      name: 'with the lower column in a later workgroup',
      n: 2 * QUANT_PASS,
      tied: [QUANT_PASS + 4, 40],
    },
    { name: 'every column', n: 96, tied: Array.from({ length: 96 }, (_, i) => 95 - i) },
  ])('breaks a tie $name toward the lowest column', async ({ n, tied }) => {
    const k = 8;
    const q = new Int8Array(k * n);
    for (const col of tied) for (let row = 0; row < k; row++) q[row * n + col] = 1;
    const scaleIndex = { count: 2 * n, at: (row: number, col: number) => (row >> 2) * n + col };
    const scales = new Float32Array(scaleIndex.count).fill(1);
    const weight = quantWeight(root, { experts: 1, k, n, bits: 4, scaleIndex }, q, scales);
    const got = await toArray(
      argmaxDot(weight.w, upload(root, new Float32Array(k).fill(1), [1, k]), undefined, {
        scales: upload(root, scales, [2, n]),
        bits: 4,
        groupSize: 4,
      }),
      ex,
    );
    expect(Array.from(got)).toEqual([Math.min(...tied)]);
  });

  // Lanes and workgroups with no units hold the seed, which loses to any
  // output.
  it.each([16, 2 * QUANT_PASS])('picks the highest of %i negative outputs', async (n) => {
    const k = 8;
    const q = new Int8Array(k * n).fill(-2);
    for (let row = 0; row < k; row++) q[row * n + n - 3] = -1;
    const scaleIndex = { count: 2 * n, at: (row: number, col: number) => (row >> 2) * n + col };
    const scales = new Float32Array(scaleIndex.count).fill(1);
    const weight = quantWeight(root, { experts: 1, k, n, bits: 4, scaleIndex }, q, scales);
    const got = await toArray(
      argmaxDot(weight.w, upload(root, new Float32Array(k).fill(1), [1, k]), undefined, {
        scales: upload(root, scales, [2, n]),
        bits: 4,
        groupSize: 4,
      }),
      ex,
    );
    expect(Array.from(got)).toEqual([n - 3]);
  });

  // The partials scratch is shared with the float route.
  it('a float and a quantW call in one submit', async () => {
    const float = planted(300, 8, 123, 'f32');
    const q = new Int8Array(8 * 16);
    for (let row = 0; row < 8; row++) q[row * 16 + 11] = 1;
    const scaleIndex = { count: 2 * 16, at: (row: number, col: number) => (row >> 2) * 16 + col };
    const scales = new Float32Array(scaleIndex.count).fill(1);
    const weight = quantWeight(root, { experts: 1, k: 8, n: 16, bits: 8, scaleIndex }, q, scales);
    const a = argmaxDot(upload(root, float.w, [300, 8]), upload(root, float.x, [1, 8]));
    const b = argmaxDot(weight.w, upload(root, new Float32Array(8).fill(1), [1, 8]), undefined, {
      scales: upload(root, scales, [2, 16]),
      bits: 8,
      groupSize: 4,
    });
    evalValues([a, b], ex);
    expect(Array.from(await toArray(a, ex))).toEqual([123]);
    expect(Array.from(await toArray(b, ex))).toEqual([11]);
  });

  it.each([
    { name: 'no scales', quant: false, err: /a quantW weight needs scales, bits and groupSize/ },
    { name: 'a bias', bias: true, err: /a quantW weight takes no bias/ },
    { name: 'x of another width', xCols: 12, err: /x cols 12 != w rows 8/ },
    { name: 'a group size that does not divide K', groupSize: 12, err: /groupSize 12 must be/ },
    { name: 'a group size that is no multiple of 4', groupSize: 2, err: /groupSize 2 must be/ },
    { name: 'scales of another size', scaleRows: 3, err: /scales must be f32 \[K\/groupSize, V\]/ },
  ])('refuses $name', (c) => {
    const { groupSize = 4, xCols = 8, scaleRows = 2 } = c;
    const weight = randomQuantWeight(root, { experts: 1, k: 8, n: 16, bits: 4, groupSize: 4 }, 1);
    const x = upload(root, new Float32Array(xCols), [1, xCols]);
    const bias = c.bias ? upload(root, new Float32Array(16), [16, 1]) : undefined;
    const scales = upload(root, new Float32Array(scaleRows * 16), [scaleRows, 16]);
    const quant = c.quant === false ? undefined : { scales, bits: 4 as const, groupSize };
    expect(() => argmaxDot(weight.w, x, bias, quant)).toThrow(c.err);
  });

  it('refuses scales, bits and groupSize with a float weight', () => {
    const w = upload(root, new Float32Array(12), [3, 4]);
    const x = upload(root, new Float32Array(4), [1, 4]);
    const scales = upload(root, new Float32Array(4), [1, 4]);
    expect(() => argmaxDot(w, x, undefined, { scales, bits: 4, groupSize: 4 })).toThrow(
      /apply to a quantW weight only/,
    );
  });
});
