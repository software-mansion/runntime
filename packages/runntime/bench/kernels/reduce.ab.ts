/** The row reductions (softmax, layerNorm, mean, topk, logitStats) and the
 *  norms composed from them (rmsNorm, groupNorm). softmax and rmsNorm pick
 *  vec4 when the row width (rmsNorm: the group) is a multiple of 4, scalar
 *  otherwise, each with and without subgroups. The rest pick no route; the
 *  cases vary dtype, row count and row width. */
import { abSuite, type AbCase, type Version } from '../ab.ts';
import type { Value } from '../../src/core/internal.ts';
import { mat, randMat } from './inputs.ts';

type Float = 'f32' | 'f16';

function rows(
  name: string,
  m: number,
  n: number,
  dtype: Float,
  op: (version: Version, x: Value) => () => Value,
): AbCase {
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    build: (version) => op(version, randMat(version, m, n, dtype)),
  };
}

const softmax = (name: string, m: number, n: number, dtype: Float) =>
  rows(name, m, n, dtype, (version, x) => () => version.lib.softmax(x));

const layerNorm = (name: string, m: number, n: number, dtype: Float, bias: boolean) =>
  rows(name, m, n, dtype, (version, x) => {
    const w = randMat(version, 1, n, dtype);
    const b = bias ? randMat(version, 1, n, dtype) : undefined;
    return () => version.lib.layerNorm(x, w, 1e-5, b);
  });

const rmsNorm = (name: string, m: number, n: number, dtype: Float) =>
  rows(name, m, n, dtype, (version, x) => {
    const w = randMat(version, 1, n, dtype);
    return () => version.lib.rmsNorm(x, w, 1e-5);
  });

/** Per-head norms over fused q | k | v rows of `heads` heads of `headDim`,
 *  EmbeddingGemma 2's way: q_norm on the q heads, k_norm on the kv heads, no
 *  weight on v. */
const qkvNorm = (
  name: string,
  m: number,
  heads: number,
  kvHeads: number,
  headDim: number,
  dtype: Float,
) =>
  rows(name, m, (heads + 2 * kvHeads) * headDim, dtype, (version, x) => {
    const w = randMat(version, 1, headDim, dtype);
    const kWeight = randMat(version, 1, headDim, dtype);
    const call = () =>
      version.lib.rmsNorm(x, w, 1e-6, {
        group: headDim,
        qkv: { kWeight, qHeads: heads, kvHeads },
      });
    // Built once here, so a base without qkv, which carries no heads in its
    // attrs, skips the case.
    if (call().pending!.attrs!.length < 5) throw new Error('rmsNorm takes no qkv');
    return call;
  });

/** Reverb's sampler: `blocks` codebooks of 1025 logits per row, then 2 padding
 *  columns. The last logit of each codebook is the mask, which the argmax
 *  skips. With `held`, also the log-probability of each slot's held code, as
 *  Reverb's coarse passes read it. */
const logitStats = (
  name: string,
  m: number,
  blocks: number,
  guided: boolean,
  withHeld = false,
): AbCase =>
  rows(name, m, blocks * 1025 + 2, 'f16', (version, x) => {
    const guide = guided ? randMat(version, m, blocks * 1025 + 2, 'f16') : undefined;
    const held = withHeld
      ? version.upload(
          Float32Array.from(version.rand(blocks * m), (v) => Math.floor((v + 1) * 512)),
          mat(blocks * m, 1),
        )
      : undefined;
    const call = () =>
      version.lib.logitStats(x, {
        blocks,
        block: 1025,
        argmaxCols: 1024,
        guide,
        guideWeight: 1.5,
        held,
      });
    // Built once here, so a base without logitStats, or without held, skips
    // the case.
    const width = call().shape.dims![1];
    if (held && width !== 3) throw new Error('logitStats takes no held');
    return call;
  });

/** The same route on a device without subgroups. */
function noSubgroups(testCase: AbCase): AbCase {
  return { ...testCase, name: `${testCase.name}, no subgroups`, noSubgroups: true };
}

abSuite('reduce', [
  softmax('softmax f16, YOLO26n PSA [400,400]', 400, 400, 'f16'),
  softmax('softmax, MiniLM scores [1536,128]', 1536, 128, 'f32'),
  softmax('softmax, one wide row [1,32768]', 1, 32768, 'f32'),
  softmax('softmax, odd row count [37,1000]', 37, 1000, 'f32'),
  // scalar: cols % 4 != 0
  softmax('softmax scalar, odd sizes [37,1001]', 37, 1001, 'f32'),
  softmax('softmax scalar f16, odd sizes [37,1001]', 37, 1001, 'f16'),
  noSubgroups(softmax('softmax, MiniLM scores [1536,128]', 1536, 128, 'f32')),
  noSubgroups(softmax('softmax scalar, odd sizes [37,1001]', 37, 1001, 'f32')),

  layerNorm('layerNorm + bias, MiniLM [128,384]', 128, 384, 'f32', true),
  layerNorm('layerNorm f16 + bias, MiniLM [512,384]', 512, 384, 'f16', true),
  layerNorm('layerNorm, streaming CMVN [500,80]', 500, 80, 'f32', false),
  layerNorm('layerNorm, wide rows [16,4096]', 16, 4096, 'f32', true),

  rows(
    'mean f16, MobileNetV4 global pool [960,49]',
    960,
    49,
    'f16',
    (version, x) => () => version.lib.mean(x),
  ),
  rows('mean, one long row [1,65536]', 1, 65536, 'f32', (version, x) => () => version.lib.mean(x)),

  rows(
    'topk 4, privacy-filter router [512,128]',
    512,
    128,
    'f32',
    (version, x) => () => version.lib.topk(x, 4),
  ),
  rows('topk 4 f16, router [64,128]', 64, 128, 'f16', (version, x) => () => version.lib.topk(x, 4)),

  logitStats('logitStats f16, no held [335,2052], 2 × 1025', 335, 2, false),
  logitStats('logitStats f16 + held, Reverb coarse pass [335,2052], 2 × 1025', 335, 2, false, true),
  logitStats('logitStats f16 + guide, Reverb fine pass [335,6152], 6 × 1025', 335, 6, true),

  rmsNorm('rmsNorm, privacy-filter [512,640]', 512, 640, 'f32'),
  rmsNorm('rmsNorm f16, privacy-filter [512,640]', 512, 640, 'f16'),
  // scalar: cols % 4 != 0
  rmsNorm('rmsNorm scalar, odd width [512,642]', 512, 642, 'f32'),
  rmsNorm('rmsNorm scalar f16, odd width [512,642]', 512, 642, 'f16'),
  noSubgroups(rmsNorm('rmsNorm, privacy-filter [512,640]', 512, 640, 'f32')),
  noSubgroups(rmsNorm('rmsNorm scalar, odd width [512,642]', 512, 642, 'f32')),
  // qkv: q, k and v heads with their own weights.
  qkvNorm(
    'rmsNorm qkv f16, EmbeddingGemma 2 sliding layer [512, 3+2+2 heads of 256]',
    512,
    3,
    2,
    256,
    'f16',
  ),
  qkvNorm(
    'rmsNorm qkv, EmbeddingGemma 2 vision [2304, 12+12+12 heads of 64]',
    2304,
    12,
    12,
    64,
    'f32',
  ),

  rows('groupNorm 1 group, Moonshine stem [500,288]', 500, 288, 'f32', (version, x) => {
    const w = randMat(version, 1, 288);
    const b = randMat(version, 1, 288);
    return () => version.lib.groupNorm(x, 1, w, b);
  }),
  rows('groupNorm per channel, HuBERT conv0 [3199,512]', 3199, 512, 'f32', (version, x) => {
    const w = randMat(version, 1, 512);
    const b = randMat(version, 1, 512);
    const call = () => version.lib.groupNorm(x, 512, w, b);
    // Built once here, so a base with one group only throws and skips the case.
    call();
    return call;
  }),
  rows('biasNorm f16, TinyASR 10 s [500,192]', 500, 192, 'f16', (version, x) => {
    const bias = randMat(version, 1, 192, 'f16');
    const logScale = randMat(version, 1, 1, 'f16');
    const bypass = { original: randMat(version, 500, 192, 'f16'), scale: bias };
    const call = () => version.lib.biasNorm(x, bias, logScale, { bypass });
    // Built once here, so a base without biasNorm throws and skips the case.
    call();
    return call;
  }),
  rows('poolRows f16, TinyASR 10 s [500,384] by 8', 500, 384, 'f16', (version, x) => {
    const weights = randMat(version, 1, 8, 'f16');
    const call = () => version.lib.poolRows(x, weights);
    call();
    return call;
  }),
]);
