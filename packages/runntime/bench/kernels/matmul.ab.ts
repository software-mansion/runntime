/** Every route gpu/dispatch/matmul.ts can pick, plus the epilogue variants,
 *  quantized weights, matmulGather, the MoE expert block and argmaxDot. Shapes
 *  come from the zoo. */
import type { Value } from '../../src/core/internal.ts';
import { abSuite, type AbCase, type Version } from '../ab.ts';
import {
  expertRoute,
  expertWeight,
  ids,
  mat,
  quantWeight,
  randMat,
  recordedRoute,
  tiledExpertWeight,
} from './inputs.ts';
import { PRIVACY_FILTER_ROUTES } from './privacyFilterRoutes.ts';

type Float = 'f32' | 'f16';
type Act = 'gelu' | 'silu' | 'tanh' | 'relu';

/** [m, k] × [k, n] with an optional bias [n], addend [m, n] and activation. */
function mm(
  name: string,
  m: number,
  k: number,
  n: number,
  opts: { dtype?: Float; bias?: boolean; addend?: boolean; act?: Act; baseRow?: number } = {},
): AbCase {
  const { dtype = 'f32' } = opts;
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    build: (version: Version) => {
      const a = randMat(version, m, k, dtype);
      const b = randMat(version, k + (opts.baseRow ?? 0), n, dtype);
      const bias = opts.bias ? randMat(version, 1, n, dtype) : undefined;
      const addend = opts.addend ? randMat(version, m, n, dtype) : undefined;
      return () =>
        version.lib.matmul(a, b, { bias, addend, activation: opts.act, baseRow: opts.baseRow });
    },
  };
}

/** The same routes on a device without subgroups, where smallm does not exist. */
function noSg(testCase: AbCase): AbCase {
  return { ...testCase, name: `${testCase.name}, no subgroups`, noSubgroups: true };
}

function quant(name: string, t: number, e: number, k: number, o: number, bits: 8 | 4): AbCase {
  const groupSize = 32;
  return {
    name,
    build: (version) => {
      const a = randMat(version, t, k);
      const { w, scales } = quantWeight(version, e, k, o, bits, groupSize);
      // The last expert, so the base row and scale offsets are nonzero.
      const baseRow = (e - 1) * k;
      const scaleBase = (e - 1) * (k / groupSize) * o;
      return () => version.lib.matmul(a, w, { scales, bits, groupSize, baseRow, scaleBase });
    },
  };
}

/** [m, k] × a whole quantW weight [k, n], with an optional bias [n], addend
 *  [m, n] and activation. */
function quantWhole(
  name: string,
  m: number,
  k: number,
  n: number,
  bits: 8 | 4,
  groupSize: number,
  opts: { dtype?: Float; bias?: boolean; addend?: boolean; act?: Act } = {},
): AbCase {
  const { dtype = 'f32' } = opts;
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    build: (version) => {
      const a = randMat(version, m, k, dtype);
      const { w, scales } = quantWeight(version, 1, k, n, bits, groupSize);
      const bias = opts.bias ? randMat(version, 1, n, dtype) : undefined;
      const addend = opts.addend ? randMat(version, m, n, dtype) : undefined;
      return () =>
        version.lib.matmul(a, w, {
          scales,
          bits,
          groupSize,
          bias,
          addend,
          activation: opts.act,
        });
    },
  };
}

function gather(name: string, t: number, e: number, k: number, n: number): AbCase {
  return {
    name,
    build: (version) => {
      const a = randMat(version, t, k);
      const w = randMat(version, e * k, n);
      const bias = randMat(version, e, n);
      const expertIdx = version.upload(ids(t, e), mat(t, 1));
      return () => version.lib.matmulGather(a, w, expertIdx, { bias });
    },
  };
}

/** The privacy filter's quantized expert block at its real size: 128
 *  experts of [640, 2·640] and [640, 640], int8. Both versions get the same
 *  ints, scales and biases, each in the layout its kernels read, so their
 *  outputs agree to float rounding. */
const MOE = { experts: 128, k: 640, n: 640, bits: 8, groupSize: 128 } as const;

type Expert = { w: Value; scales: Value; bias: Value };
/** moeUp and moeDown of a base from before the checkpoint layout: quantW
 *  tiles, glu and lin as two weights, scales in groups of rows. */
interface TiledLib {
  moeUp(x: Value, route: Value, glu: Expert, lin: Expert, opts: object): Value;
  moeDown(act: Value, route: Value, down: Expert, residual: Value, opts: object): Value;
}
/** That base takes 5 arguments in moeUp. */
const readsTiles = (version: Version) => version.lib.moeUp.length === 5;
const tiledOpts = { bits: MOE.bits, groupSize: MOE.k };

/** A route [tokens, 8]: recorded from real text, or `expertRoute`'s worst case
 *  when none is given. */
function moeRoute(version: Version, tokens: number, recorded?: string): Value {
  const route = recorded ? recordedRoute(recorded) : expertRoute(tokens, MOE.experts);
  return version.upload(route, mat(route.length / 8, 8));
}

/** moeUp's result in a version's layout: a base that reads tiles returns the
 *  activation [T·4, N], the checkpoint layout glu and lin [T·4, 2N] for
 *  moeDown to activate. */
function moeUpOf(version: Version, tokens: number, recorded?: string): () => Value {
  const dims = [MOE.experts, MOE.k, 2 * MOE.n] as const;
  const x = randMat(version, tokens, MOE.k);
  const route = moeRoute(version, tokens, recorded);
  const bias = version.rand(MOE.experts * 2 * MOE.n);
  if (readsTiles(version)) {
    const glu = tiledExpertWeight(version, dims, [0, MOE.n], MOE.bits, bias);
    const lin = tiledExpertWeight(version, dims, [MOE.n, MOE.n], MOE.bits, bias);
    const lib = version.lib as unknown as TiledLib;
    return () => lib.moeUp(x, route, glu, lin, tiledOpts);
  }
  const gateUp = expertWeight(version, dims, MOE.bits, MOE.groupSize, bias);
  return () => version.lib.moeUp(x, route, gateUp, MOE);
}

/** moeDown on `act`, moeUp's result in the version's layout. */
function moeDownOf(version: Version, tokens: number, recorded?: string): (act: Value) => Value {
  const dims = [MOE.experts, MOE.k, MOE.n] as const;
  const route = moeRoute(version, tokens, recorded);
  const bias = version.rand(MOE.experts * MOE.n);
  const residual = randMat(version, tokens, MOE.n);
  if (readsTiles(version)) {
    const down = tiledExpertWeight(version, dims, [0, MOE.n], MOE.bits, bias);
    const lib = version.lib as unknown as TiledLib;
    return (act) => lib.moeDown(act, route, down, residual, tiledOpts);
  }
  const down = expertWeight(version, dims, MOE.bits, MOE.groupSize, bias);
  return (act) => version.lib.moeDown(act, route, down, residual, MOE);
}

/** The outputs differ by layout: a base that reads tiles returns the
 *  activation, the checkpoint layout glu and lin. The moeUp + moeDown cases
 *  compare the block's output. */
function moeUp(name: string, tokens: number, recorded?: string): AbCase {
  return { name, build: (version) => moeUpOf(version, tokens, recorded) };
}

/** The inputs differ by layout, like moeUp's outputs, so the outputs do too. */
function moeDown(name: string, tokens: number, recorded?: string): AbCase {
  return {
    name,
    build: (version) => {
      const width = readsTiles(version) ? MOE.k : 2 * MOE.k;
      const act = randMat(version, tokens * 4, width);
      const call = moeDownOf(version, tokens, recorded);
      return () => call(act);
    },
  };
}

function moeBlock(name: string, tokens: number, recorded?: string): AbCase {
  return {
    name,
    build: (version) => {
      const up = moeUpOf(version, tokens, recorded);
      const down = moeDownOf(version, tokens, recorded);
      return () => down(up());
    },
  };
}

/** argmaxDot over a quantW weight [n, v] in scale groups of 32. */
function argmaxDotQuant(name: string, v: number, n: number, bits: 8 | 4): AbCase {
  return {
    name,
    needs: ['shader-f16'],
    build: (version) => {
      const x = randMat(version, 1, n, 'f16');
      const { w, scales } = quantWeight(version, 1, n, v, bits, 32);
      const call = () => version.lib.argmaxDot(w, x, undefined, { scales, bits, groupSize: 32 });
      // A base without the quantW route throws here and the case skips.
      call();
      return call;
    },
  };
}

/** With `bias`, a zero f32 bias [v], so the result matches a version
 *  without the bias input. */
function argmaxDot(name: string, v: number, n: number, dtype: Float = 'f32', bias = false): AbCase {
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    build: (version) => {
      const w = randMat(version, v, n, dtype);
      const x = randMat(version, 1, n, dtype);
      const b = bias ? version.upload(new Float32Array(v), mat(v, 1)) : undefined;
      return () => version.lib.argmaxDot(w, x, b);
    },
  };
}

abSuite('matmul', [
  // gemvVec4: m = 1, n a multiple of 4.
  mm('gemvVec4, Moonshine-tiny decode [1,288]×[288,864]', 1, 288, 864),
  mm('gemvVec4 f16 + bias + gelu, Whisper fc1 [1,768]×[768,3072]', 1, 768, 3072, {
    dtype: 'f16',
    bias: true,
    act: 'gelu',
  }),
  mm('gemvVec4 + tanh [1,288]×[288,288]', 1, 288, 288, { act: 'tanh' }),
  mm('gemvVec4 + gelu, MiniLM fc1 on one token [1,384]×[384,1536]', 1, 384, 1536, {
    act: 'gelu',
  }),
  mm('gemvVec4 f16 + bias + gelu, MiniLM fc1 on one token [1,384]×[384,1536]', 1, 384, 1536, {
    dtype: 'f16',
    bias: true,
    act: 'gelu',
  }),
  mm('gemvVec4 f16 + bias, MobileNetV4 classifier [1,1280]×[1280,1000]', 1, 1280, 1000, {
    dtype: 'f16',
    bias: true,
  }),
  // gemv: the same with n not a multiple of 4.
  mm('gemv + addend, odd N [1,288]×[288,33]', 1, 288, 33, { addend: true }),

  // smallm: subgroups, 4 ≤ m ≤ 32, m and n multiples of 4. When tiledVec4 also
  // fits, only for n < 1024 (TILED_MIN_N_FEW_ROWS).
  mm('smallm + addend, MiniLM fc2 bucket 32 [32,1536]×[1536,384]', 32, 1536, 384, {
    bias: true,
    addend: true,
  }),
  mm('smallm, K not a multiple of 32 [4,100]×[100,64]', 4, 100, 64),

  // tiledVec4: m ≥ 8, k ≥ 64, k and n multiples of 4, f32 or f16.
  mm('tiledVec4, MiniLM qkv bucket 16, n ≥ 1024 so not smallm [16,384]×[384,1152]', 16, 384, 1152, {
    bias: true,
  }),
  mm(
    'tiledVec4 + gelu, MiniLM fc1 bucket 16, n ≥ 1024 so not smallm [16,384]×[384,1536]',
    16,
    384,
    1536,
    {
      bias: true,
      act: 'gelu',
    },
  ),
  mm(
    'tiledVec4 f16, MiniLM qkv bucket 32, n ≥ 1024 so not smallm [32,384]×[384,1152]',
    32,
    384,
    1152,
    {
      dtype: 'f16',
    },
  ),
  mm('tiledVec4, MiniLM qkv bucket 128 [128,384]×[384,1152]', 128, 384, 1152, { bias: true }),
  mm('tiledVec4 + silu, m not a multiple of the tile [130,200]×[200,300]', 130, 200, 300, {
    act: 'silu',
  }),
  mm('tiledVec4 + addend, MiniLM fc2 bucket 512 [512,1536]×[1536,384]', 512, 1536, 384, {
    bias: true,
    addend: true,
  }),
  mm('tiledVec4, B past 2^24 elements [9,2560]×[2560,9728]', 9, 2560, 9728),
  mm('tiledVec4 f16, MiniLM qkv bucket 64 [64,384]×[384,1152]', 64, 384, 1152, {
    dtype: 'f16',
    bias: true,
  }),
  mm('tiledVec4 f16, YOLO26n PSA [64,400]×[400,400]', 64, 400, 400, { dtype: 'f16' }),
  mm('tiledVec4 f16 + gelu + addend [256,384]×[384,1536]', 256, 384, 1536, {
    dtype: 'f16',
    bias: true,
    act: 'gelu',
    addend: true,
  }),

  // tiled: f32, m ≥ 8, when tiledVec4 does not fit.
  mm('tiled, privacy-filter unembed, N=33 [64,640]×[640,33]', 64, 640, 33),

  // plain: everything else.
  mm('plain, m = 2 [2,384]×[384,384]', 2, 384, 384),
  mm('plain, m = 1 with tanh, N not a multiple of 4 [1,288]×[288,287]', 1, 288, 287, {
    act: 'tanh',
  }),
  mm('plain f16, YOLO26n PSA scores, K=32 [400,32]×[32,400]', 400, 32, 400, { dtype: 'f16' }),
  mm('plain f16, N not a multiple of 4 [64,640]×[640,33]', 64, 640, 33, { dtype: 'f16' }),
  mm('plain f16 + relu, m = 6 [6,128]×[128,128]', 6, 128, 128, { dtype: 'f16', act: 'relu' }),
  mm('plain, expert view baseRow, privacy-filter [32,640]×[640,640]', 32, 640, 640, {
    baseRow: 3 * 640,
  }),

  // Without subgroups, smallm shapes fall to tiledVec4 or plain.
  noSg(mm('tiledVec4, MiniLM qkv bucket 16 [16,384]×[384,1152]', 16, 384, 1152, { bias: true })),
  noSg(mm('plain, m = 4 [4,384]×[384,1152]', 4, 384, 1152)),

  // Quantized weights, privacy-filter MoE expert: matmulQuantW whatever m.
  quant('quantW int8, privacy-filter expert [32,640]×[640,640]', 32, 16, 640, 640, 8),
  quant('quantW int4, privacy-filter expert [32,640]×[640,640]', 32, 16, 640, 640, 4),
  quant('quantW int8, decode [1,640]×[640,640]', 1, 16, 640, 640, 8),

  // Quantized weights, whole: the tiled route from 48·1024 outputs (m · n),
  // matmulQuantW below, its one-row kernel for one row of int4 with 16 scale
  // groups or more.
  quantWhole('quantW int4 whole, q|k projection [256,1024]×[1024,2304]', 256, 1024, 2304, 4, 32),
  quantWhole('quantW int8 whole, per channel [256,2048]×[2048,1024]', 256, 2048, 1024, 8, 2048),
  quantWhole(
    'quantW int8 whole f16 + bias, MiniLM qkv 256 tokens [256,384]×[384,1152]',
    256,
    384,
    1152,
    8,
    32,
    {
      dtype: 'f16',
      bias: true,
    },
  ),
  quantWhole('quantW int4 whole, decode [1,1024]×[1024,2304]', 1, 1024, 2304, 4, 32),
  quantWhole('quantW int4 whole, decode 17 scale groups [1,544]×[544,2048]', 1, 544, 2048, 4, 32),
  quantWhole('quantW int4 whole, decode per channel [1,2048]×[2048,2048]', 1, 2048, 2048, 4, 2048),
  quantWhole('quantW int4 whole f16, LLM decode [1,1536]×[1536,6144]', 1, 1536, 6144, 4, 32, {
    dtype: 'f16',
  }),
  quantWhole(
    'quantW int4 whole f16 + addend, LLM decode [1,6144]×[6144,1536]',
    1,
    6144,
    1536,
    4,
    32,
    { dtype: 'f16', addend: true },
  ),
  quantWhole(
    'quantW int8 whole f16 + bias, MiniLM qkv 16 tokens [16,384]×[384,1152]',
    16,
    384,
    1152,
    8,
    32,
    {
      dtype: 'f16',
      bias: true,
    },
  ),
  quantWhole(
    'quantW int4 whole f16 + gelu, MiniLM fc1 16 tokens [16,384]×[384,1536]',
    16,
    384,
    1536,
    4,
    32,
    {
      dtype: 'f16',
      bias: true,
      act: 'gelu',
    },
  ),
  quantWhole(
    'quantW int8 whole f16 + addend, MiniLM fc2 16 tokens [16,1536]×[1536,384]',
    16,
    1536,
    384,
    8,
    32,
    {
      dtype: 'f16',
      bias: true,
      addend: true,
    },
  ),
  quantWhole(
    'quantW int8 whole f16 + bias, LLM decode [1,2048]×[2048,2048]',
    1,
    2048,
    2048,
    8,
    64,
    {
      dtype: 'f16',
      bias: true,
    },
  ),
  // matmulQuantW: fewer than 32 rows on a wide N, past 48·1024 outputs.
  quantWhole('quantW int8 whole, wide decode [1,2048]×[2048,65536]', 1, 2048, 65536, 8, 32),
  quantWhole('quantW int8 whole, LLM MLP 4 rows [4,4096]×[4096,14336]', 4, 4096, 14336, 8, 32),

  // matmulGather: one expert per row.
  gather('matmulGather f32, privacy-filter [64,640], 16 experts', 64, 16, 640, 640),

  // moeUp and moeDown: quantized experts routed by topk. Routes recorded from
  // real text, and one with no expert reuse, the worst case for the cache.
  moeUp(
    'moeUp int8, privacy-filter real route 220 tokens',
    220,
    PRIVACY_FILTER_ROUTES.disclaimer220,
  ),
  moeUp(
    'moeUp int8, privacy-filter real route 2000 tokens',
    2000,
    PRIVACY_FILTER_ROUTES.disclaimer2000,
  ),
  moeUp('moeUp int8, privacy-filter no expert reuse 220 tokens', 220),
  moeDown(
    'moeDown int8, privacy-filter real route 220 tokens',
    220,
    PRIVACY_FILTER_ROUTES.disclaimer220,
  ),
  moeDown(
    'moeDown int8, privacy-filter real route 2000 tokens',
    2000,
    PRIVACY_FILTER_ROUTES.disclaimer2000,
  ),
  moeDown('moeDown int8, privacy-filter no expert reuse 220 tokens', 220),
  moeBlock(
    'moeUp + moeDown int8, privacy-filter real route 220 tokens',
    220,
    PRIVACY_FILTER_ROUTES.disclaimer220,
  ),
  moeBlock('moeUp + moeDown int8, privacy-filter no expert reuse 220 tokens', 220),

  // argmaxDot: greedy next token.
  argmaxDot('argmaxDot, Moonshine-tiny vocab [32768,288]', 32768, 288),
  argmaxDot('argmaxDot f16, streaming-medium [32768,640]', 32768, 640, 'f16'),
  // hasBias: a version without it ignores the zero bias.
  argmaxDot('argmaxDot f16 + bias, Whisper vocab [51865,768]', 51865, 768, 'f16', true),
  argmaxDotQuant('argmaxDot f16 int4, [640,32768]', 32768, 640, 4),
  argmaxDotQuant('argmaxDot f16 int8, [640,32768]', 32768, 640, 8),
  argmaxDotQuant('argmaxDot f16 int4, 4 scale groups [128,32768]', 32768, 128, 4),
  argmaxDotQuant('argmaxDot f16 int8, 4 scale groups [128,32768]', 32768, 128, 8),
]);
