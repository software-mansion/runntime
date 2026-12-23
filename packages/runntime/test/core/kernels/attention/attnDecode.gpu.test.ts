import { describe, expect, it } from 'vitest';
import { toArray } from '../../../../src/core/gpu/eval.ts';
import { sdpa } from '../../../../src/core/graph/ops.ts';
import {
  ATTN_DECODE_CHUNK,
  ATTN_DECODE_MAX_CHUNKS,
} from '../../../../src/core/kernels/attention/attnDecode.ts';
import {
  expectClose,
  gpu,
  gpuWithoutSubgroups,
  randomF32,
  requireFeature,
  upload,
} from '../../../gpu.ts';
import { checkSdpa, sdpaRef, type SdpaCase } from './checkSdpa.ts';

const main = await gpu();
const withoutSubgroups = await gpuWithoutSubgroups();
const { root, ex } = main;

/** Decode as a model runs it: one query at the end of the cache. */
const decode = (kvLen: number, opts: Partial<SdpaCase> = {}): SdpaCase => ({
  qLen: 1,
  kvLen,
  qHeads: 4,
  kvHeads: 2,
  headDim: 16,
  windowRight: 0,
  qPosOffset: kvLen - 1,
  ...opts,
});

describe('attnDecode kernels', () => {
  // Routes are picked in gpu/dispatch/attention.ts: qLen = 1 takes decode
  // while the query sees up to ATTN_DECODE_CHUNK keys and decodeSplit past
  // it. Neither uses subgroups, so both devices run the same kernels.
  const CASES: { name: string; c: SdpaCase }[] = [
    // decode: keys seen <= ATTN_DECODE_CHUNK
    { name: 'one key (decode)', c: decode(1) },
    { name: 'odd key count (decode)', c: decode(7) },
    { name: 'fewer keys than columns (decode)', c: decode(7, { headDim: 64 }) },
    { name: 'at the chunk (decode)', c: decode(ATTN_DECODE_CHUNK) },
    { name: 'headDim 1 (decode)', c: decode(40, { headDim: 1 }) },
    { name: 'headDim 37 (decode)', c: decode(40, { headDim: 37 }) },
    // decode: 256 / ceil(headDim / 4) threads share the keys of a column
    // group: 4 at headDim 256, 3 from 257 with a partial last group, 2 from 341
    { name: 'headDim 256 (decode)', c: decode(40, { headDim: 256 }) },
    { name: 'headDim 257 (decode)', c: decode(40, { headDim: 257 }) },
    { name: 'headDim 340 (decode)', c: decode(40, { headDim: 340 }) },
    { name: 'headDim 341 (decode)', c: decode(40, { headDim: 341 }) },
    { name: 'headDim 512, the widest sdpa takes (decode)', c: decode(40, { headDim: 512 }) },
    // decode: the window keeps the keys seen under the chunk on a long cache
    { name: 'a sliding window on a long cache (decode)', c: decode(1000, { windowLeft: 10 }) },
    {
      name: 'a window of the chunk on a long cache (decode)',
      c: decode(1000, { windowLeft: ATTN_DECODE_CHUNK - 1 }),
    },
    { name: 'a sliding window (decode)', c: decode(200, { windowLeft: 10 }) },
    { name: 'sinks (decode)', c: decode(200, { sinks: true }) },
    { name: 'a scale of 0.4 at the chunk (decode)', c: decode(ATTN_DECODE_CHUNK, { scale: 0.4 }) },
    { name: 'a scale of 0.4 and sinks (decode)', c: decode(40, { scale: 0.4, sinks: true }) },
    { name: 'every query head on one kv head (decode)', c: decode(50, { kvHeads: 1 }) },
    { name: '72 query heads (decode)', c: decode(50, { qHeads: 72, kvHeads: 8 }) },
    {
      name: 'full attention, not at the end (decode)',
      c: decode(50, { windowRight: Infinity, qPosOffset: 10 }),
    },
    // decode: windowLeft 0 past the last key leaves the query no key, so it comes out 0
    {
      name: 'a query that sees no key, with sinks (decode)',
      c: decode(5, { windowLeft: 0, windowRight: Infinity, qPosOffset: 9, sinks: true }),
    },
    // decode: no key seen is no split, however long the cache
    {
      name: 'a query that sees no key on a long cache, with sinks (decode)',
      c: decode(300, { windowLeft: 0, windowRight: Infinity, qPosOffset: 400, sinks: true }),
    },
    // decodeSplit: keys seen > ATTN_DECODE_CHUNK
    { name: 'one key past the chunk (decodeSplit)', c: decode(ATTN_DECODE_CHUNK + 1) },
    {
      name: 'every chunk full (decodeSplit)',
      c: decode(ATTN_DECODE_CHUNK * ATTN_DECODE_MAX_CHUNKS),
    },
    {
      name: 'a window one key past the chunk on a long cache (decodeSplit)',
      c: decode(1000, { windowLeft: ATTN_DECODE_CHUNK }),
    },
    // decodeSplit: past ATTN_DECODE_MAX_CHUNKS chunks a chunk takes several rounds
    {
      name: 'one key past the chunk cap (decodeSplit)',
      c: decode(ATTN_DECODE_CHUNK * ATTN_DECODE_MAX_CHUNKS + 1),
    },
    { name: 'past the chunk cap (decodeSplit)', c: decode(5000) },
    {
      name: 'past the chunk cap, headDim 37, sinks and a scale of 0.4 (decodeSplit)',
      c: decode(4999, { headDim: 37, sinks: true, scale: 0.4 }),
    },
    {
      name: 'past the chunk cap, headDim 512 and sinks (decodeSplit)',
      c: decode(5000, { headDim: 512, qHeads: 2, kvHeads: 1, sinks: true }),
    },
    { name: 'headDim 37 (decodeSplit)', c: decode(600, { headDim: 37 }) },
    { name: 'headDim 257 (decodeSplit)', c: decode(600, { headDim: 257 }) },
    { name: 'headDim 512 (decodeSplit)', c: decode(600, { headDim: 512 }) },
    { name: 'a sliding window (decodeSplit)', c: decode(1000, { windowLeft: 600 }) },
    { name: 'sinks (decodeSplit)', c: decode(1000, { sinks: true }) },
    {
      name: 'a scale of 0.4 one key past the chunk (decodeSplit)',
      c: decode(ATTN_DECODE_CHUNK + 1, { scale: 0.4 }),
    },
    {
      name: 'a scale of 0.4 and sinks (decodeSplit)',
      c: decode(1000, { scale: 0.4, sinks: true }),
    },
    { name: 'every query head on one kv head (decodeSplit)', c: decode(600, { kvHeads: 1 }) },
    { name: '72 query heads (decodeSplit)', c: decode(600, { qHeads: 72, kvHeads: 8 }) },
  ];
  it.for(
    (['main', 'noSubgroups'] as const).flatMap((device) =>
      (['f32', 'f16'] as const).flatMap((dtype) => CASES.map((c) => ({ device, dtype, ...c }))),
    ),
  )('$dtype $name on $device', async ({ device, dtype, c }, ctx) => {
    const dev = device === 'main' ? main : withoutSubgroups;
    if (dtype === 'f16') requireFeature(ctx, dev.root, 'shader-f16');
    await checkSdpa(dev, c, dtype);
  });

  // decodeSplit: keys and values past 2^24 elements
  it('a cache past 2^24 elements (decodeSplit)', () =>
    checkSdpa(main, decode(4200, { qHeads: 8, kvHeads: 8, headDim: 512 })));

  // decodeSplit: two calls in one submit share the split scratch, so the
  // second must not overwrite partials the first merge has not read yet.
  it('two chained calls in one submit (decodeSplit)', async () => {
    const shape = { qLen: 1, kvLen: 600, qHeads: 4, kvHeads: 4, headDim: 16 };
    const window = { windowLeft: Infinity, windowRight: 0, qPosOffset: 599 };
    const q = randomF32(64, 1);
    const k = randomF32(600 * 64, 2);
    const v = randomF32(600 * 64, 3);
    const kv = (data: Float32Array) => upload(root, data, [600, 64]);
    const opts = { ...shape, ...window, scale: 0.25 };
    const first = sdpa(upload(root, q, [1, 64]), kv(k), kv(v), opts);
    const got = await toArray(sdpa(first, kv(v), kv(k), opts), ex);
    const firstWant = Float32Array.from(sdpaRef(q, k, v, opts));
    expectClose(got, sdpaRef(firstWant, v, k, opts), { atol: 2e-5, rtol: 1e-4 });
  });

  it('refuses a head wider than 512', () => {
    const q = upload(root, new Float32Array(516), [1, 516]);
    const kv = upload(root, new Float32Array(4 * 516), [4, 516]);
    const opts = {
      qHeads: 1,
      kvHeads: 1,
      headDim: 516,
      windowLeft: Infinity,
      windowRight: 0,
      qPosOffset: 3,
    };
    expect(() => sdpa(q, kv, kv, opts)).toThrow(/headDim 516 exceeds the kernel's max \(512\)/);
  });

  it('refuses segments', () => {
    const q = upload(root, new Float32Array(8), [1, 8]);
    const kv = upload(root, new Float32Array(32), [4, 8]);
    const segments = upload(root, new Float32Array(2), [1, 2]);
    const opts = {
      qHeads: 1,
      kvHeads: 1,
      headDim: 8,
      windowLeft: Infinity,
      windowRight: 0,
      qPosOffset: 3,
    };
    expect(() => sdpa(q, kv, kv, { ...opts, segments })).toThrow(/segments need qLen > 1/);
  });
});
