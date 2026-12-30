import { describe, expect, it } from 'vitest';
import {
  layerNorm,
  logitStats,
  mean,
  rmsNorm,
  softmax,
  topk,
  biasNorm,
  poolRows,
} from '../../../../src/core/graph/ops.ts';
import { hwc4Input, input, meta } from '../values.ts';

describe('reductions over the last dim', () => {
  it('mean gives one value per row, in the input dtype', () => {
    expect(mean(input([4, 8], 'f16')).shape).toEqual(meta([4, 1], 'f16'));
  });

  it('softmax keeps the shape', () => {
    expect(softmax(input([4, 8], 'f16')).shape).toEqual(meta([4, 8], 'f16'));
  });

  it.each([
    ['mean', mean],
    ['softmax', softmax],
  ] as const)('%s rejects anything but 2D', (_, op) => {
    expect(() => op(input([8]))).toThrow(/expected a 2D/);
  });
});

describe('masked softmax', () => {
  // 5×5 attention scores, a [start, end) key range per row
  const x = input([5, 5]);
  const segments = input([5, 2]);

  it('takes segments as a second input', () => {
    const c = softmax(x, { segments, windowLeft: 2, windowRight: 0 });
    expect(c.shape).toEqual(meta([5, 5]));
    expect(c.pending?.inputs).toEqual([x, segments]);
    // attrs: masked, windowLeft, windowRight
    expect(c.pending?.attrs).toEqual([1, 2, 0]);
  });

  it('runs unmasked without segments', () => {
    expect(softmax(x).pending?.attrs).toEqual([0, 0, 0]);
  });

  it('carries unbounded windows as a large finite number', () => {
    const [, left, right] = softmax(x, { segments }).pending!.attrs!;
    expect(Number.isFinite(left)).toBe(true);
    expect(left).toBeGreaterThan(1e9);
    expect(right).toBe(left);
  });

  it.each([
    {
      name: 'scores that are not square',
      x: input([4, 8]),
      segments: input([4, 2]),
      error: /needs square scores, got \[4, 8\]/,
    },
    {
      name: 'segments of the wrong size',
      segments: input([5]),
      error: /segments must be f32 \[5, 2\]/,
    },
    { name: 'f16 segments', segments: input([5, 2], 'f16'), error: /segments must be f32/ },
    {
      name: 'a negative window',
      opts: { windowLeft: -1 },
      error: /windowLeft must be a non-negative integer or Infinity, got -1/,
    },
    {
      name: 'a fractional window',
      opts: { windowRight: 0.5 },
      error: /windowRight must be a non-negative integer or Infinity, got 0.5/,
    },
  ])('rejects $name', ({ x: xIn = x, segments: s = segments, opts, error }) => {
    expect(() => softmax(xIn, { segments: s, ...opts })).toThrow(error);
  });
});

describe('layerNorm', () => {
  const x = input([4, 8]);

  it('keeps the shape and carries eps', () => {
    const weight = input([8]);
    const bias = input([8]);
    const c = layerNorm(x, weight, 1e-6, bias);
    expect(c.shape).toEqual(meta([4, 8]));
    expect(c.pending).toMatchObject({ scalar: 1e-6, inputs: [x, weight, bias] });
  });

  it('works without a bias, with eps 1e-5 by default', () => {
    expect(layerNorm(x, input([8])).pending).toMatchObject({ scalar: 1e-5 });
  });

  it.each(['f32', 'f16'] as const)('keeps an hwc4 image hwc4, over its channels, %s', (dtype) => {
    const image = hwc4Input(8, 3, 5, dtype);
    expect(layerNorm(image, input([8], dtype)).shape).toEqual(image.shape);
  });

  it('rejects an hwc4 image whose channels are not a multiple of 4', () => {
    expect(() => layerNorm(hwc4Input(6, 3, 5, 'f32'), input([6]))).toThrow(
      expect.objectContaining({
        name: 'Error',
        message: 'layerNorm: an hwc4 image needs channels a multiple of 4, got 6',
      }),
    );
  });

  it('rejects a weight per padded lane of an hwc4 image', () => {
    expect(() => layerNorm(hwc4Input(8, 3, 5, 'f32'), input([15]))).toThrow(
      /weight must be f32 \[N\] = 8 elems/,
    );
  });

  it.each([
    {
      name: 'a weight of the wrong length',
      weight: input([4]),
      error: /weight must be f32 \[N\] = 8 elems/,
    },
    { name: 'an f16 weight on f32', weight: input([8], 'f16'), error: /weight must be f32/ },
    {
      name: 'a bias of the wrong length',
      bias: input([4]),
      error: /bias must be f32 \[N\] = 8 elems/,
    },
    { name: 'eps of 0', eps: 0, error: /eps must be positive/ },
    { name: 'a negative eps', eps: -1e-5, error: /eps must be positive/ },
    { name: 'eps NaN', eps: NaN, error: /eps must be positive/ },
  ])('rejects $name', ({ weight = input([8]), bias, eps = 1e-5, error }) => {
    expect(() => layerNorm(x, weight, eps, bias)).toThrow(error);
  });
});

describe('rmsNorm', () => {
  const x = input([4, 8]);

  it('keeps the shape and carries eps', () => {
    const weight = input([8]);
    const c = rmsNorm(x, weight, 1e-5);
    expect(c.shape).toEqual(meta([4, 8]));
    // attrs: group, scale, normScale, qHeads, kvHeads
    expect(c.pending).toMatchObject({
      op: 'rmsNorm',
      scalar: 1e-5,
      inputs: [x, weight],
      attrs: [8, 1, 1, 0, 0],
    });
  });

  it('keeps f16, with eps 1e-6 by default', () => {
    const c = rmsNorm(input([4, 8], 'f16'), input([8], 'f16'));
    expect(c.shape).toEqual(meta([4, 8], 'f16'));
    expect(c.pending).toMatchObject({ scalar: 1e-6 });
  });

  it.each([
    { name: 'one weight shared by every run', weight: [4] },
    { name: 'a weight slice per run', weight: [8] },
  ])('normalizes runs of group columns, with $name', ({ weight }) => {
    const c = rmsNorm(x, input(weight), 1e-6, { group: 4 });
    expect(c.shape).toEqual(meta([4, 8]));
    expect(c.pending?.attrs).toEqual([4, 1, 1, 0, 0]);
  });

  it('adds a residual and scales the sum', () => {
    const weight = input([8]);
    const residual = input([4, 8]);
    const c = rmsNorm(x, weight, 1e-6, { residual, scale: 0.5, normScale: 2 });
    expect(c.pending).toMatchObject({
      inputs: [x, weight, residual],
      attrs: [8, 0.5, 2, 0, 0],
    });
  });

  // Rows of 2 q heads, 1 k head and 1 v head of 2.
  it('norms q and k heads with their own weights, kWeight last', () => {
    const [weight, kWeight, residual] = [input([2]), input([2]), input([4, 8])];
    const c = rmsNorm(x, weight, 1e-6, {
      group: 2,
      residual,
      qkv: { kWeight, qHeads: 2, kvHeads: 1 },
    });
    expect(c.pending).toMatchObject({
      inputs: [x, weight, residual, kWeight],
      attrs: [2, 1, 1, 2, 1],
    });
  });

  it.each([
    { name: 'a 1D input', x: input([8]), error: /expected a 2D/ },
    {
      name: 'a weight of the wrong length',
      weight: input([4]),
      error: /weight must be f32 with 8 elems/,
    },
    {
      name: 'a grouped weight of neither length',
      weight: input([2]),
      opts: { group: 4 },
      error: /weight must be f32 with 4 or 8 elems/,
    },
    { name: 'an f16 weight on f32', weight: input([8], 'f16'), error: /weight must be f32/ },
    { name: 'eps of 0', eps: 0, error: /eps must be positive/ },
    { name: 'eps NaN', eps: NaN, error: /eps must be positive/ },
    {
      name: 'a group that does not divide the row',
      opts: { group: 3 },
      error: /group 3 must divide the row width 8/,
    },
    { name: 'a group of 0', opts: { group: 0 }, error: /group 0 must divide/ },
    {
      name: 'a residual of the wrong shape',
      opts: { residual: input([4, 4]) },
      error: /residual must be f32 \[4, 8\]/,
    },
    {
      name: 'an f16 residual on f32',
      opts: { residual: input([4, 8], 'f16') },
      error: /residual must be f32/,
    },
    {
      name: 'qkv with more heads than a row holds',
      weight: input([2]),
      opts: { group: 2, qkv: { kWeight: input([2]), qHeads: 3, kvHeads: 2 } },
      error: /at most 4 heads in a row/,
    },
    {
      name: 'qkv with no k heads',
      weight: input([2]),
      opts: { group: 2, qkv: { kWeight: input([2]), qHeads: 2, kvHeads: 0 } },
      error: /kvHeads 0 positive/,
    },
    {
      name: 'qkv with a weight a slice per run',
      weight: input([8]),
      opts: { group: 2, qkv: { kWeight: input([2]), qHeads: 2, kvHeads: 1 } },
      error: /qkv needs a f32 weight of 2 elems, got \(8,f32\)/,
    },
    {
      name: 'qkv with an f16 kWeight on f32',
      weight: input([2]),
      opts: { group: 2, qkv: { kWeight: input([2], 'f16'), qHeads: 2, kvHeads: 1 } },
      error: /qkv needs a f32 kWeight of 2 elems, got \(2,f16\)/,
    },
  ])('rejects $name', ({ x: xIn = x, weight = input([8]), eps = 1e-6, opts, error }) => {
    expect(() => rmsNorm(xIn, weight, eps, opts)).toThrow(error);
  });
});

describe('topk', () => {
  it('packs 4 ids then 4 weights per row, as f32', () => {
    expect(topk(input([3, 32], 'f16'), 4).shape).toEqual(meta([3, 8]));
  });

  it('takes exactly 4 columns', () => {
    expect(topk(input([3, 4]), 4).shape).toEqual(meta([3, 8]));
  });

  it.each([
    { name: 'k other than 4', x: input([3, 32]), k: 2, error: /only k=4 is supported, got 2/ },
    {
      name: 'fewer columns than k',
      x: input([3, 3]),
      k: 4,
      error: /need at least 4 columns, got 3/,
    },
  ])('rejects $name', ({ x, k, error }) => {
    expect(() => topk(x, k)).toThrow(error);
  });
});

describe('logitStats', () => {
  const opts = { blocks: 2, block: 5, argmaxCols: 4 };

  it('gives an argmax and a log-probability per block of each row, block-major, as f32', () => {
    const y = logitStats(input([3, 12], 'f16'), opts);
    expect(y.shape).toEqual(meta([6, 2]));
    expect(y.pending?.attrs).toEqual([2, 5, 4, 0, 0, 0]);
  });

  it('takes a guide as a second input', () => {
    const x = input([3, 10]);
    const guide = input([3, 10]);
    const y = logitStats(x, { ...opts, guide, guideWeight: 0.5 });
    expect(y.pending?.inputs).toEqual([x, guide]);
    expect(y.pending?.attrs).toEqual([2, 5, 4, 1, 0.5, 0]);
  });

  it('takes held columns as a second input and gives a third column', () => {
    const x = input([3, 10]);
    const held = input([6, 1]);
    const y = logitStats(x, { ...opts, held });
    expect(y.pending?.inputs).toEqual([x, held]);
    expect(y.pending?.attrs).toEqual([2, 5, 4, 0, 0, 1]);
    expect(y.shape).toEqual(meta([6, 3]));
  });

  it('takes held columns after the guide', () => {
    const x = input([3, 10]);
    const guide = input([3, 10]);
    const held = input([6, 1]);
    const y = logitStats(x, { ...opts, guide, guideWeight: 0.5, held });
    expect(y.pending?.inputs).toEqual([x, guide, held]);
    expect(y.pending?.attrs).toEqual([2, 5, 4, 1, 0.5, 1]);
    expect(y.shape).toEqual(meta([6, 3]));
  });

  it.each([
    { name: 'zero blocks', o: { blocks: 0 }, error: /must be positive, argmaxCols <= block/ },
    { name: 'a fractional block', o: { block: 2.5 }, error: /must be positive/ },
    { name: 'argmaxCols past the block', o: { argmaxCols: 6 }, error: /argmaxCols <= block/ },
    { name: 'blocks past the row', o: { blocks: 3 }, error: /3 blocks of 5 exceed 12 cols/ },
    {
      name: 'a guide of another shape',
      o: { guide: input([3, 10]) },
      error: /guide must be f32 \[3, 12\] like x/,
    },
    {
      name: 'a guide of another dtype',
      o: { guide: input([3, 12], 'f16') },
      error: /guide must be f32 \[3, 12\] like x/,
    },
    { name: 'a guide weight that is not finite', o: { guideWeight: Infinity }, error: /finite/ },
    {
      name: 'held of another size',
      o: { held: input([5, 1]) },
      error: /held must be f32 with 6 elements/,
    },
    {
      name: 'held that is not f32',
      o: { held: input([6, 1], 'f16') },
      error: /held must be f32 with 6 elements/,
    },
  ])('rejects $name', ({ o, error }) => {
    expect(() => logitStats(input([3, 12]), { ...opts, ...o })).toThrow(error);
  });
});

describe('biasNorm', () => {
  const x = input([3, 8]);
  const bypass = { original: input([3, 8]), scale: input([8]) };

  it('keeps the shape, and takes a bypass as two more inputs', () => {
    expect(biasNorm(x, input([8]), input([1])).shape).toEqual(meta([3, 8]));
    const c = biasNorm(x, input([8]), input([1]), { bypass });
    expect(c.pending?.inputs.slice(3)).toEqual([bypass.original, bypass.scale]);
  });

  it.each([
    { name: 'a bias of another width', bias: input([4]), error: /bias must be f32 with 8 elems/ },
    { name: 'two log scales', logScale: input([2]), error: /logScale must be f32 with 1 elems/ },
    {
      name: 'an original of another shape',
      opts: { bypass: { ...bypass, original: input([2, 8]) } },
      error: /original must be f32 with 24 elems/,
    },
    {
      name: 'a bypass scale of another dtype',
      opts: { bypass: { ...bypass, scale: input([8], 'f16') } },
      error: /bypass scale must be f32 with 8 elems, got \(8,f16\)/,
    },
  ])('rejects $name', ({ bias = input([8]), logScale = input([1]), opts, error }) => {
    expect(() => biasNorm(x, bias, logScale, opts)).toThrow(error);
  });

  it('rejects a width that is not a multiple of 4', () => {
    expect(() => biasNorm(input([3, 6]), input([6]), input([1]))).toThrow(/multiple of 4/);
  });
});

describe('poolRows', () => {
  it('rounds a partial last run up', () => {
    expect(poolRows(input([9, 5], 'f16'), input([4], 'f16')).shape).toEqual(meta([3, 5], 'f16'));
  });

  it('rejects weights of another dtype', () => {
    expect(() => poolRows(input([9, 5], 'f16'), input([4]))).toThrow(
      /weights dtype f32 must match/,
    );
  });
});
