import { describe, expect, it } from 'vitest';
import {
  localAttention,
  rope,
  sdpa,
  sdpaPacked,
  relativeAttentionWeights,
  applyAttentionWeights,
} from '../../../../src/core/graph/ops.ts';
import { ROPE_LAYOUTS } from '../../../../src/core/kernels/attention/rope.ts';
import { input, meta } from '../values.ts';

// 4 query heads sharing 2 kv heads (GQA), 8 values per head
const QH = 4;
const KVH = 2;
const HD = 8;
const heads = { qHeads: QH, kvHeads: KVH, headDim: HD };
const causal = { ...heads, windowLeft: Infinity, windowRight: 0 };
const full = { ...heads, windowLeft: Infinity, windowRight: Infinity };

/** q of `qLen` rows, k and v of `kvLen` rows. */
function qkv(qLen: number, kvLen: number) {
  return {
    q: input([qLen, QH * HD]),
    k: input([kvLen, KVH * HD]),
    v: input([kvLen, KVH * HD]),
  };
}

describe('sdpa', () => {
  it('gives one output row per query row', () => {
    const { q, k, v } = qkv(5, 7);
    const c = sdpa(q, k, v, causal);
    expect(c.shape).toEqual(meta([5, QH * HD]));
    expect(c.pending?.op).toBe('attn');
    expect(c.pending?.attrs?.slice(0, 3)).toEqual([QH, KVH, HD]);
  });

  it('carries an unbounded window as a large finite number', () => {
    const { q, k, v } = qkv(5, 7);
    const [, , , left, right] = sdpa(q, k, v, causal).pending!.attrs!;
    expect(Number.isFinite(left)).toBe(true);
    expect(left).toBeGreaterThan(1e9);
    expect(right).toBe(0);
  });

  it.each([
    { name: 'decode (one query row)', qLen: 1, kvLen: 7, opts: { ...causal, qPosOffset: 6 } },
    { name: 'cross-attention, more queries than keys', qLen: 5, kvLen: 3, opts: full },
    {
      name: 'a sliding window',
      qLen: 5,
      kvLen: 5,
      opts: { ...heads, windowLeft: 2, windowRight: 0 },
    },
    { name: 'every query head on one kv head', qLen: 5, kvLen: 5, opts: { ...causal, kvHeads: 1 } },
  ])('accepts $name', ({ qLen, kvLen, opts }) => {
    const q = input([qLen, QH * HD]);
    const kv = input([kvLen, opts.kvHeads * HD]);
    expect(sdpa(q, kv, kv, opts).shape).toEqual(meta([qLen, QH * HD]));
  });

  it('takes sinks and packed-sequence segments as extra inputs', () => {
    const { q, k, v } = qkv(5, 5);
    const sinks = input([QH]);
    const segments = input([5, 2]);
    const c = sdpa(q, k, v, { ...causal, sinks, segments, maxSegment: 3 });
    expect(c.pending?.inputs).toEqual([q, k, v, sinks, segments]);
  });

  it('carries a key bias as attrs, not an input', () => {
    const { q, k, v } = qkv(5, 7);
    const c = sdpa(q, k, v, { ...causal, keyBias: { start: 2, end: 7, value: -1.5 } });
    expect(c.pending?.inputs).toEqual([q, k, v]);
    expect(c.pending?.attrs?.slice(11)).toEqual([1, 2, 7, -1.5]);
  });

  it.each([
    { name: '1/√headDim by default', scale: undefined, want: 1 / Math.sqrt(HD) },
    { name: 'the scale it is given', scale: 0.5, want: 0.5 },
    { name: 'a scale of 0', scale: 0, want: 0 },
  ])('carries $name as attrs[10]', ({ scale, want }) => {
    const { q, k, v } = qkv(5, 7);
    expect(sdpa(q, k, v, { ...causal, scale }).pending?.attrs?.[10]).toBe(want);
  });

  it.each([
    {
      name: 'q cols that are not qHeads·headDim',
      q: input([5, 30]),
      error: /q cols 30 != qHeads\*headDim 32/,
    },
    {
      name: 'k cols that are not kvHeads·headDim',
      k: input([7, 8]),
      error: /k cols 8 != kvHeads\*headDim 16/,
    },
    { name: 'v rows that differ from k rows', v: input([6, 16]), error: /v rows 6 != k rows 7/ },
    {
      name: 'v cols that are not kvHeads·headDim',
      v: input([7, 8]),
      error: /v cols 8 != kvHeads\*headDim 16/,
    },
    {
      name: 'mixed dtypes',
      v: input([7, 16], 'f16'),
      error: /must share a dtype, got f32\/f32\/f16/,
    },
  ])('rejects $name', ({ q, k, v, error }) => {
    const base = qkv(5, 7);
    expect(() => sdpa(q ?? base.q, k ?? base.k, v ?? base.v, causal)).toThrow(error);
  });

  it.each([
    {
      name: 'qHeads not divisible by kvHeads',
      opts: { ...causal, kvHeads: 3 },
      error: /qHeads 4 not divisible by kvHeads 3/,
    },
    { name: 'zero kv heads', opts: { ...causal, kvHeads: 0 }, error: /not divisible by kvHeads 0/ },
    {
      name: 'a negative window',
      opts: { ...causal, windowLeft: -1 },
      error: /windowLeft -1 must be a non-negative integer/,
    },
    {
      name: 'a fractional window',
      opts: { ...causal, windowRight: 0.5 },
      error: /windowRight 0.5 must be/,
    },
    {
      name: 'a negative qPosOffset',
      opts: { ...causal, qPosOffset: -1 },
      error: /qPosOffset -1 must be a non-negative integer/,
    },
    {
      name: 'queries past the last key under a causal mask',
      opts: { ...causal, qPosOffset: 3 },
      error: /qPosOffset\+qLen 8 exceeds key rows kvLen 7/,
    },
    {
      name: 'sinks of the wrong length',
      opts: { ...causal, sinks: input([2]) },
      error: /sinks must be f32 with 4 elems/,
    },
    {
      name: 'segments of the wrong size',
      opts: { ...causal, segments: input([5]) },
      error: /segments must be f32 \[qLen, 2\] = 10 elems/,
    },
    {
      name: 'maxSegment without segments',
      opts: { ...causal, maxSegment: 3 },
      error: /maxSegment needs segments/,
    },
    {
      name: 'a fractional maxSegment',
      opts: { ...causal, segments: input([5, 2]), maxSegment: 1.5 },
      error: /maxSegment 1.5 must be a positive integer/,
    },
    {
      name: 'a key bias past the last key',
      opts: { ...causal, keyBias: { start: 3, end: 8, value: 1 } },
      error: /keyBias keys \[3, 8\) must lie within the 7 keys/,
    },
    {
      name: 'a key bias range that ends before it starts',
      opts: { ...causal, keyBias: { start: 4, end: 2, value: 1 } },
      error: /keyBias keys \[4, 2\)/,
    },
    {
      name: 'a fractional key bias range',
      opts: { ...causal, keyBias: { start: 0.5, end: 2, value: 1 } },
      error: /keyBias keys \[0.5, 2\)/,
    },
    {
      name: 'a key bias that is not finite',
      opts: { ...causal, keyBias: { start: 0, end: 2, value: NaN } },
      error: /keyBias value NaN must be finite/,
    },
    { name: 'a NaN scale', opts: { ...causal, scale: NaN }, error: /scale NaN must be finite/ },
    {
      name: 'an infinite scale',
      opts: { ...causal, scale: Infinity },
      error: /scale Infinity must be finite/,
    },
  ])('rejects $name', ({ opts, error }) => {
    const { q, k, v } = qkv(5, 7);
    expect(() => sdpa(q, k, v, opts)).toThrow(error);
  });

  it('rejects segments on decode', () => {
    const { q, k, v } = qkv(1, 7);
    expect(() => sdpa(q, k, v, { ...causal, segments: input([1, 2]) })).toThrow(
      /segments need qLen > 1/,
    );
  });

  it('rejects a key bias on decode', () => {
    const { q, k, v } = qkv(1, 7);
    expect(() => sdpa(q, k, v, { ...causal, keyBias: { start: 0, end: 2, value: 1 } })).toThrow(
      /keyBias needs qLen > 1/,
    );
  });

  it.each([
    { name: 'decode', qLen: 1 },
    { name: 'prefill', qLen: 2 },
  ])('takes a head of 512 on $name', ({ qLen }) => {
    const q = input([qLen, 512]);
    const kv = input([2, 512]);
    const c = sdpa(q, kv, kv, { ...full, qHeads: 1, kvHeads: 1, headDim: 512 });
    expect(c.shape).toEqual(meta([qLen, 512]));
  });

  it.each([
    { name: 'decode', qLen: 1, headDim: 640, max: 512 },
    { name: 'prefill', qLen: 2, headDim: 640, max: 512 },
  ])('rejects a head size over the $name kernel limit of $max', ({ qLen, headDim, max }) => {
    const x = input([qLen, headDim]);
    expect(() => sdpa(x, x, x, { ...full, qHeads: 1, kvHeads: 1, headDim })).toThrow(
      new RegExp(`headDim ${headDim} exceeds the kernel's max \\(${max}\\)`),
    );
  });
});

describe('sdpaPacked', () => {
  // q, k and v side by side: (4 + 2·2) heads of 8
  const packed = (t: number) => input([t, (QH + 2 * KVH) * HD]);

  it('reads q, k and v from one tensor and gives the q-shaped output', () => {
    const c = sdpaPacked(packed(5), causal);
    expect(c.shape).toEqual(meta([5, QH * HD]));
    expect(c.pending?.attrs?.[9]).toBe(1); // the packed flag
  });

  it.each([
    { name: '1/√headDim by default', scale: undefined, want: 1 / Math.sqrt(HD) },
    { name: 'the scale it is given', scale: 0.5, want: 0.5 },
  ])('carries $name as attrs[10]', ({ scale, want }) => {
    expect(sdpaPacked(packed(5), { ...causal, scale }).pending?.attrs?.[10]).toBe(want);
  });

  it.each([
    {
      name: 'cols that are not (qHeads + 2·kvHeads)·headDim',
      x: input([5, 60]),
      opts: causal,
      error: /qkv cols 60 != \(qHeads \+ 2\*kvHeads\)\*headDim = 64/,
    },
    { name: 'a single row', x: packed(1), opts: causal, error: /qLen must be > 1/ },
    {
      name: 'an offset under a causal mask',
      x: packed(5),
      opts: { ...causal, qPosOffset: 1 },
      error: /exceeds key rows/,
    },
    {
      name: 'a scale that is not finite',
      x: packed(5),
      opts: { ...causal, scale: NaN },
      error: /sdpaPacked: scale NaN must be finite/,
    },
  ])('rejects $name', ({ x, opts, error }) => {
    expect(() => sdpaPacked(x, opts)).toThrow(error);
  });

  it('allows an offset when the right side is unbounded', () => {
    expect(sdpaPacked(packed(5), { ...full, qPosOffset: 1 }).shape).toEqual(meta([5, QH * HD]));
  });
});

describe('rope', () => {
  const tables = (t: number, headDim = HD) => ({
    cos: input([t, headDim]),
    sin: input([t, headDim]),
  });

  it('rotates every head of x', () => {
    const { cos, sin } = tables(5);
    const c = rope(input([5, 32], 'f16'), cos, sin, { headDim: HD, layout: 'interleaved' });
    expect(c.shape).toEqual(meta([5, 32], 'f16'));
    // headDim, srcStart, width, the layout's index in ROPE_LAYOUTS, ropesPerHead
    expect(c.pending?.attrs).toEqual([HD, 0, 32, 0, 1]);
  });

  it.each(['interleaved', 'half'] as const)('carries the %s layout', (layout) => {
    const { cos, sin } = tables(5);
    const c = rope(input([5, 32]), cos, sin, { headDim: HD, layout });
    expect(ROPE_LAYOUTS[c.pending!.attrs![3]!]).toBe(layout);
  });

  it('carries the ropes a head holds', () => {
    const { cos, sin } = tables(5);
    const c = rope(input([5, 32]), cos, sin, { headDim: HD, layout: 'half', ropesPerHead: 2 });
    expect(c.pending?.attrs).toEqual([HD, 0, 32, 1, 2]);
  });

  // Interleaved pairs are neighbours however a head is split, so the node,
  // and the pipeline key built from it, are those of one rope a head.
  it('carries one rope a head for the interleaved layout, whatever ropesPerHead', () => {
    const { cos, sin } = tables(5);
    const opts = { headDim: HD, layout: 'interleaved' } as const;
    const split = rope(input([5, 32]), cos, sin, { ...opts, ropesPerHead: 2 });
    expect(split.pending?.attrs).toEqual([HD, 0, 32, 0, 1]);
    expect(split.pending?.attrs).toEqual(rope(input([5, 32]), cos, sin, opts).pending?.attrs);
  });

  // A head of 8 splits into 1, 2 or 4 ropes of an even number of columns.
  it.each([0, 1.5, 3, 8, -2, NaN])('rejects ropesPerHead %s', (n) => {
    const { cos, sin } = tables(5);
    expect(() =>
      rope(input([5, 32]), cos, sin, { headDim: HD, layout: 'half', ropesPerHead: n }),
    ).toThrow(
      expect.objectContaining({
        name: 'Error',
        message: expect.stringMatching(/ropesPerHead .* must split headDim 8/),
      }),
    );
  });

  it.each([
    { name: 'no layout', opts: { headDim: HD } },
    { name: 'an unknown layout', opts: { headDim: HD, layout: 'rotate_half' } },
    { name: 'a layout in another case', opts: { headDim: HD, layout: 'Half' } },
  ])('rejects $name', ({ opts }) => {
    const { cos, sin } = tables(5);
    // @ts-expect-error the type requires layout to be 'half' or 'interleaved'
    expect(() => rope(input([5, 32]), cos, sin, opts)).toThrow(
      expect.objectContaining({
        name: 'Error',
        message: expect.stringMatching(/layout must be 'half' or 'interleaved'/),
      }),
    );
  });

  it('rotates one section of a wider slab, like the k part of a fused qkv', () => {
    const { cos, sin } = tables(5);
    const c = rope(input([5, 64]), cos, sin, {
      headDim: HD,
      layout: 'half',
      srcStart: 32,
      width: 16,
    });
    expect(c.shape).toEqual(meta([5, 16]));
    expect(c.pending?.attrs).toEqual([HD, 32, 16, 1, 1]);
  });

  it.each([
    {
      name: 'an odd headDim',
      opts: { headDim: 7 },
      error: /headDim 7 must be a positive even integer/,
    },
    {
      name: 'an odd srcStart',
      opts: { headDim: HD, srcStart: 3, width: 8 },
      error: /srcStart 3 must be a non-negative even integer/,
    },
    {
      name: 'a section past the end',
      opts: { headDim: HD, srcStart: 24, width: 16 },
      error: /window \[24, 40\) exceeds 32 input cols/,
    },
    {
      name: 'a width that is not whole heads',
      opts: { headDim: HD, width: 12 },
      error: /width 12 must be a multiple of headDim 8/,
    },
  ])('rejects $name', ({ opts, error }) => {
    const { cos, sin } = tables(5);
    expect(() => rope(input([5, 32]), cos, sin, { layout: 'half', ...opts })).toThrow(error);
  });

  it.each([
    {
      name: 'tables for the wrong length',
      cos: input([4, HD]),
      error: /cos must be f32 \[T,headDim\] = 40 elems, got 32/,
    },
    { name: 'f16 tables', cos: input([5, HD], 'f16'), error: /cos must be f32/ },
  ])('rejects $name', ({ cos, error }) => {
    expect(() =>
      rope(input([5, 32]), cos, input([5, HD]), { headDim: HD, layout: 'half' }),
    ).toThrow(error);
  });
});

describe('localAttention', () => {
  // 2 heads of 8, a window of 3 keys
  const local = { heads: 2, headDim: HD, window: 3, kScale: 1, softcap: 50 };

  it('gives one output row of heads·headDim per row', () => {
    const c = localAttention(input([5, 48]), input([3, 16]), input([HD]), local);
    expect(c.shape).toEqual(meta([5, 16]));
    expect(c.pending?.op).toBe('localAttention');
    expect(c.pending?.attrs).toEqual([2, HD, 3, 1, 50]);
  });

  it('carries the softplus multiplier of qScale last', () => {
    const c = localAttention(input([5, 48]), input([3, 16]), input([HD]), {
      ...local,
      qScaleSoftplus: 0.25,
    });
    expect(c.pending?.attrs).toEqual([2, HD, 3, 1, 50, 0.25]);
  });

  it.each([
    {
      name: 'a qkv that is not 3·heads·headDim wide',
      qkv: input([5, 40]),
      error: /48 cols, got 40/,
    },
    {
      name: 'rel rows for another window',
      rel: input([4, 16]),
      error: /rel must be f32 \[3, 16\]/,
    },
    { name: 'f16 rel rows', rel: input([3, 16], 'f16'), error: /rel must be f32/ },
    { name: 'a qScale of the wrong length', qScale: input([4]), error: /qScale must be f32 \[8\]/ },
    {
      name: 'a window past 32',
      opts: { window: 33 },
      error: /window 33 must be an integer from 1 to 32/,
    },
    {
      name: 'a head not a multiple of 4',
      opts: { headDim: 6 },
      error: /headDim 6 a multiple of 4/,
    },
    { name: 'a zero softcap', opts: { softcap: 0 }, error: /softcap must be positive/ },
    {
      name: 'a NaN softplus multiplier',
      opts: { qScaleSoftplus: NaN },
      error: /qScaleSoftplus must be finite, got NaN/,
    },
  ])(
    'rejects $name',
    ({ qkv = input([5, 48]), rel = input([3, 16]), qScale = input([HD]), opts = {}, error }) => {
      expect(() => localAttention(qkv, rel, qScale, { ...local, ...opts })).toThrow(error);
    },
  );
});

describe('relativeAttentionWeights', () => {
  const opts = { heads: 2, queryDim: 8, positionDim: 4 };

  it('gives a row of weights per head and query', () => {
    const c = relativeAttentionWeights(input([5, 40], 'f16'), input([9, 8], 'f16'), opts);
    expect(c.shape).toEqual(meta([10, 5], 'f16'));
    expect(c.pending?.attrs).toEqual([2, 8, 4]);
  });

  it.each([
    { name: 'x of another width', x: input([5, 32]), error: /x cols 32 != heads/ },
    {
      name: 'positions for another length',
      positions: input([5, 8]),
      error: /positions must be f32 \[9, 8\], got f32 \[5, 8\]/,
    },
    {
      name: 'positions of another dtype',
      positions: input([9, 8], 'f16'),
      error: /got f16 \[9, 8\]/,
    },
    { name: 'a queryDim of 6', bad: { queryDim: 6 }, error: /must be multiples of 4/ },
  ])('rejects $name', ({ x = input([5, 40]), positions = input([9, 8]), bad, error }) => {
    expect(() => relativeAttentionWeights(x, positions, { ...opts, ...bad })).toThrow(error);
  });
});

describe('applyAttentionWeights', () => {
  it('keeps the shape of the values', () => {
    const c = applyAttentionWeights(input([10, 5]), input([5, 24]));
    expect(c.shape).toEqual(meta([5, 24]));
    expect(c.pending?.attrs).toEqual([2]);
  });

  it.each([
    { name: 'values of another length', v: input([6, 24]), error: /must be \[heads · T, T\]/ },
    { name: 'values of another dtype', v: input([5, 24], 'f16'), error: /for v f16/ },
    { name: 'heads of 6 columns', v: input([5, 12]), error: /2 heads of a multiple of 4/ },
  ])('rejects $name', ({ v, error }) => {
    expect(() => applyAttentionWeights(input([10, 5]), v)).toThrow(error);
  });
});
