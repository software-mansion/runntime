/** Every route gpu/dispatch/attention.ts can pick, plus local attention and
 *  rope. Windows are (left, right): causal is (Infinity, 0), full is
 *  (Infinity, Infinity). sdpa runs at scale 1, which a base without the
 *  scale option ignores and computes alike. */
import { abSuite, type AbCase } from '../ab.ts';
import { mat, randMat } from './inputs.ts';

type Float = 'f32' | 'f16';

interface Attn {
  qLen: number;
  kvLen: number;
  qHeads: number;
  kvHeads: number;
  headDim: number;
  dtype?: Float;
  causal?: boolean;
  window?: number;
  sinks?: boolean;
  keyBias?: { start: number; end: number; value: number };
  noSubgroups?: boolean;
}

function sdpa(name: string, o: Attn): AbCase {
  const { qLen, kvLen, qHeads, kvHeads, headDim, dtype = 'f32' } = o;
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    noSubgroups: o.noSubgroups,
    build: (version) => {
      const q = randMat(version, qLen, qHeads * headDim, dtype);
      const k = randMat(version, kvLen, kvHeads * headDim, dtype);
      const v = randMat(version, kvLen, kvHeads * headDim, dtype);
      const sinks = o.sinks ? randMat(version, 1, qHeads) : undefined;
      const windowLeft = o.window ?? Infinity;
      const windowRight = o.causal ? 0 : (o.window ?? Infinity);
      // A causal query block sits at the end of the keys, like a decoder step.
      const qPosOffset = o.causal ? kvLen - qLen : undefined;
      const call = () =>
        version.lib.sdpa(q, k, v, {
          qHeads,
          kvHeads,
          headDim,
          windowLeft,
          windowRight,
          qPosOffset,
          scale: 1,
          sinks,
          keyBias: o.keyBias,
        });
      // A base that refuses the shape throws here and the case skips.
      const probe = call();
      // A base without keyBias ignores it, so the case skips there too. The
      // key bias is the last four attrs.
      if (o.keyBias && probe.pending?.attrs?.at(-4) !== 1) throw new Error('sdpa takes no keyBias');
      return call;
    },
  };
}

/** MiniLM-style packed qkv [T, 3·H·hd], each row attending to its own segment. */
function packed(name: string, t: number, heads: number, headDim: number, dtype: Float): AbCase {
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    build: (version) => {
      const qkv = randMat(version, t, 3 * heads * headDim, dtype);
      // Two sentences in one batch: rows attend within their own half.
      const half = t / 2;
      const seg = Float32Array.from({ length: t * 2 }, (_, i) =>
        i >> 1 < half ? (i & 1 ? half : 0) : i & 1 ? t : half,
      );
      const segments = version.upload(seg, mat(t, 2));
      return () =>
        version.lib.sdpaPacked(qkv, {
          qHeads: heads,
          kvHeads: heads,
          headDim,
          windowLeft: Infinity,
          windowRight: Infinity,
          scale: 1,
          segments,
          maxSegment: half,
        });
    },
  };
}

/** A base without the layout and ropesPerHead options ignores them and pairs
 *  interleaved. */
function rope(
  name: string,
  t: number,
  width: number,
  headDim: number,
  dtype: Float,
  layout: 'half' | 'interleaved' = 'interleaved',
  ropesPerHead = 1,
): AbCase {
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    build: (version) => {
      const x = randMat(version, t, width, dtype);
      const cos = randMat(version, t, headDim);
      const sin = randMat(version, t, headDim);
      return () => version.lib.rope(x, cos, sin, { headDim, layout, ropesPerHead });
    },
  };
}

/** Local attention on EmbeddingGemma 2 audio shapes. With `softplus`, q's
 *  scale goes through the softplus, as the tower runs it. */
function local(
  name: string,
  t: number,
  heads: number,
  headDim: number,
  window: number,
  dtype: Float,
  softplus = false,
): AbCase {
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    build: (version) => {
      // A base without the op throws here, which skips the case.
      const { localAttention } = version.lib;
      if (typeof localAttention !== 'function') throw new Error('no localAttention op');
      const qkv = randMat(version, t, 3 * heads * headDim, dtype);
      const rel = randMat(version, window, heads * headDim);
      const qScale = randMat(version, 1, headDim);
      const call = () =>
        localAttention(qkv, rel, qScale, {
          heads,
          headDim,
          window,
          kScale: Math.log1p(Math.E) / Math.LN2,
          softcap: 50,
          qScaleSoftplus: softplus ? headDim ** -0.5 / Math.LN2 : undefined,
        });
      // Built once here, so a base that drops the softplus skips the case.
      if (softplus && call().pending!.attrs!.length < 6) throw new Error('no qScaleSoftplus');
      return call;
    },
  };
}

/** Zipformer's attention weights over `t` frames, or their use on values. The
 *  op is built once in `build`, so a base without it throws and skips the
 *  case. */
function zipformerAttention(
  name: string,
  op: 'relativeAttentionWeights' | 'applyAttentionWeights',
  t: number,
  heads: number,
): AbCase {
  return {
    name,
    needs: ['shader-f16'],
    build: (version) => {
      const { relativeAttentionWeights, applyAttentionWeights } = version.lib;
      const opts = { heads, queryDim: 32, positionDim: 4 };
      const x = randMat(version, t, heads * 68, 'f16');
      const positions = randMat(version, 2 * t - 1, heads * 4, 'f16');
      const weights = randMat(version, heads * t, t, 'f16');
      const v = randMat(version, t, heads * 12, 'f16');
      const call = () =>
        op === 'relativeAttentionWeights'
          ? relativeAttentionWeights(x, positions, opts)
          : applyAttentionWeights(weights, v);
      call();
      return call;
    },
  };
}

abSuite('attention', [
  // decode: one query that sees up to 256 keys.
  sdpa('decode, Moonshine-tiny self-attn, 8 heads hd 36, kv 120', {
    qLen: 1,
    kvLen: 120,
    qHeads: 8,
    kvHeads: 8,
    headDim: 36,
    causal: true,
  }),
  sdpa('decode f16, hd 64, kv 256', {
    qLen: 1,
    kvLen: 256,
    qHeads: 8,
    kvHeads: 8,
    headDim: 64,
    dtype: 'f16',
    causal: true,
  }),
  sdpa('decode, hd no multiple of 4, hd 37', {
    qLen: 1,
    kvLen: 64,
    qHeads: 4,
    kvHeads: 4,
    headDim: 37,
  }),

  sdpa('decode f16, GQA 8/1 heads hd 256, window 512, kv 16', {
    qLen: 1,
    kvLen: 16,
    qHeads: 8,
    kvHeads: 1,
    headDim: 256,
    dtype: 'f16',
    causal: true,
    window: 511,
  }),
  sdpa('decode f16, GQA 8/1 heads hd 512, kv 16', {
    qLen: 1,
    kvLen: 16,
    qHeads: 8,
    kvHeads: 1,
    headDim: 512,
    dtype: 'f16',
    causal: true,
  }),

  // decodeSplit: one query that sees more than 256 keys.
  sdpa('decodeSplit, Moonshine-tiny cross-attn, kv 1500', {
    qLen: 1,
    kvLen: 1500,
    qHeads: 8,
    kvHeads: 8,
    headDim: 36,
  }),
  sdpa('decodeSplit f16, GQA 14/2 heads hd 64, kv 2048', {
    qLen: 1,
    kvLen: 2048,
    qHeads: 14,
    kvHeads: 2,
    headDim: 64,
    dtype: 'f16',
  }),

  sdpa('decodeSplit f16, GQA 8/1 heads hd 256, window 512 of kv 1009', {
    qLen: 1,
    kvLen: 1009,
    qHeads: 8,
    kvHeads: 1,
    headDim: 256,
    dtype: 'f16',
    causal: true,
    window: 511,
  }),
  sdpa('decodeSplit f16, GQA 8/1 heads hd 512, kv 1009', {
    qLen: 1,
    kvLen: 1009,
    qHeads: 8,
    kvHeads: 1,
    headDim: 512,
    dtype: 'f16',
    causal: true,
  }),

  // flash: qLen > 1, subgroups, hd % 16 = 0.
  sdpa('flash, 8 lanes, privacy-filter 14/2 heads hd 64, window 128, sinks', {
    qLen: 512,
    kvLen: 512,
    qHeads: 14,
    kvHeads: 2,
    headDim: 64,
    window: 128,
    sinks: true,
  }),
  sdpa('flash f16, 8 lanes, streaming encoder hd 64, causal', {
    qLen: 256,
    kvLen: 256,
    qHeads: 8,
    kvHeads: 8,
    headDim: 64,
    dtype: 'f16',
    causal: true,
  }),
  sdpa('flash, 4 lanes, hd 48', {
    qLen: 128,
    kvLen: 128,
    qHeads: 6,
    kvHeads: 6,
    headDim: 48,
  }),
  sdpa('flash f16 + key bias, Reverb 12/6 heads hd 128, 335 rows over 640 keys', {
    qLen: 335,
    kvLen: 640,
    qHeads: 12,
    kvHeads: 6,
    headDim: 128,
    dtype: 'f16',
    keyBias: { start: 55, end: 305, value: 1 },
  }),
  sdpa('flash, 8 lanes, GQA 16/4 heads hd 64, causal', {
    qLen: 256,
    kvLen: 256,
    qHeads: 16,
    kvHeads: 4,
    headDim: 64,
    causal: true,
  }),
  sdpa('flash f16, EmbeddingGemma 2 sliding layer 4/2 heads hd 256, window 512', {
    qLen: 512,
    kvLen: 512,
    qHeads: 4,
    kvHeads: 2,
    headDim: 256,
    dtype: 'f16',
    window: 512,
  }),
  sdpa('flash, EmbeddingGemma 2 full layer 4/1 heads hd 512', {
    qLen: 512,
    kvLen: 512,
    qHeads: 4,
    kvHeads: 1,
    headDim: 512,
  }),
  packed('flash packed + segments, MiniLM bucket 128, hd 32', 128, 12, 32, 'f32'),
  packed('flash packed f16 + segments, MiniLM bucket 512, hd 32', 512, 12, 32, 'f16'),

  // rowsSubgroupSplit: f32, subgroups, hd % 16 ≠ 0.
  sdpa('rowsSubgroupSplit, Moonshine-tiny encoder hd 36', {
    qLen: 200,
    kvLen: 200,
    qHeads: 8,
    kvHeads: 8,
    headDim: 36,
  }),
  sdpa('rowsSubgroupSplit, Moonshine-base encoder hd 52', {
    qLen: 200,
    kvLen: 200,
    qHeads: 8,
    kvHeads: 8,
    headDim: 52,
  }),

  // rows: f16 with hd % 16 ≠ 0, or no subgroups with short keys.
  sdpa('rows f16, Moonshine-tiny encoder hd 36', {
    qLen: 200,
    kvLen: 200,
    qHeads: 8,
    kvHeads: 8,
    headDim: 36,
    dtype: 'f16',
  }),
  sdpa('rows, MiniLM bucket 16 hd 32', {
    qLen: 16,
    kvLen: 16,
    qHeads: 12,
    kvHeads: 12,
    headDim: 32,
    noSubgroups: true,
  }),

  // rowsSplit: f32, no subgroups, more than 96 keys.
  sdpa('rowsSplit, MiniLM bucket 128 hd 32', {
    qLen: 128,
    kvLen: 128,
    qHeads: 12,
    kvHeads: 12,
    headDim: 32,
    noSubgroups: true,
  }),
  sdpa('rowsSplit + key bias, Reverb 12/6 heads hd 128, 335 rows over 640 keys', {
    qLen: 335,
    kvLen: 640,
    qHeads: 12,
    kvHeads: 6,
    headDim: 128,
    keyBias: { start: 55, end: 305, value: 1 },
    noSubgroups: true,
  }),

  // batch: more than 4,194,240 (row, head) pairs and not flash.
  sdpa('batch f16, 65536 × 64 heads hd 8, kv 16', {
    qLen: 65536,
    kvLen: 16,
    qHeads: 64,
    kvHeads: 1,
    headDim: 8,
    dtype: 'f16',
  }),

  // localAttention: its own kernel.
  local(
    'localAttention, EmbeddingGemma 2 audio 30 s, 8 heads hd 128, window 12',
    750,
    8,
    128,
    12,
    'f32',
  ),
  local('localAttention f16, EmbeddingGemma 2 audio 30 s', 750, 8, 128, 12, 'f16'),
  local('localAttention softplus f16, EmbeddingGemma 2 audio 30 s', 750, 8, 128, 12, 'f16', true),

  rope('rope, privacy-filter q [512,896] hd 64', 512, 896, 64, 'f32'),
  rope('rope f16, Moonshine-tiny [200,288] hd 36', 200, 288, 36, 'f16'),
  rope('rope half f16, EmbeddingGemma 2 q [512,1024] hd 256', 512, 1024, 256, 'f16', 'half'),
  rope(
    'rope half, 2 ropes a head, EmbeddingGemma 2 vision q|k [256,1536] hd 64',
    256,
    1536,
    64,
    'f32',
    'half',
    2,
  ),
  zipformerAttention(
    'relativeAttentionWeights f16, TinyASR 10 s',
    'relativeAttentionWeights',
    500,
    4,
  ),
  zipformerAttention('applyAttentionWeights f16, TinyASR 10 s', 'applyAttentionWeights', 500, 4),
]);
