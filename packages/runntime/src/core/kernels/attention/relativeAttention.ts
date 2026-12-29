/** Zipformer's self-attention, split where the model splits it: one kernel
 *  makes the attention weights, which every attention module of a layer
 *  reuses, the other applies them to a module's values.
 *
 *  Weights: x [T, H · (2Q + P)] holds each frame's queries, then its keys,
 *  then its position queries, head after head, and positions [2T − 1, H · P]
 *  one row per offset:
 *
 *      score[h, i, j] = Σ q[i, h] · k[j, h] + Σ p[i, h] · positions[T − 1 − i + j, h]
 *      weights[h · T + i, j] = softmax over j
 *
 *  One workgroup per (head, query). Each thread takes every 64th key and
 *  keeps a running max and sum, a tree in workgroup memory combines them, and
 *  a second pass over the scores writes the weights. The scores are computed
 *  again there: T has no bound, so workgroup memory cannot hold a row.
 *
 *  Values: out[i, h · D + c] = Σ_j weights[h · T + i, j] · v[j, h · D + c],
 *  one thread per 4 output columns. Q, P and D are multiples of 4. Sums in
 *  f32. */

import tgpu, { d, std } from 'typegpu';
import type { TgpuRoot } from 'typegpu';
import { cachedBindGroup, cachedUniform } from '../../gpu/dispatchCache.ts';
import {
  type FloatBuffer,
  flatIndex,
  flatWorkgroupId,
  type KernelHandle,
  makeHandle,
  WORKGROUP_SIZE,
} from '../common.ts';
import type { Elem } from '../elem.ts';
import { NEG_FLT_MAX, treeMaxSum } from '../reduce/softmax.ts';

/** Widths in vec4 words. */
const WeightsDims = d.struct({
  frames: d.u32,
  heads: d.u32,
  queryWords: d.u32,
  positionWords: d.u32,
});

function makeWeightsVariant(elem: Elem) {
  const layout = tgpu.bindGroupLayout({
    x: { storage: d.arrayOf(elem.vec4), access: 'readonly' },
    positions: { storage: d.arrayOf(elem.vec4), access: 'readonly' },
    out: { storage: d.arrayOf(elem.scalar), access: 'mutable' },
    dims: { uniform: WeightsDims },
  });
  const store = elem.scalar;

  const score = (head: number, i: number, j: number): number => {
    'use gpu';
    const D = layout.$.dims;
    const rowWords = D.heads * (2 * D.queryWords + D.positionWords);
    const q = i * rowWords + head * D.queryWords;
    const k = j * rowWords + (D.heads + head) * D.queryWords;
    let sum = d.f32(0);
    for (let w = d.u32(0); w < D.queryWords; w++) {
      sum += std.dot(d.vec4f(layout.$.x[q + w]!), d.vec4f(layout.$.x[k + w]!));
    }
    const p = i * rowWords + 2 * D.heads * D.queryWords + head * D.positionWords;
    const offset = ((D.frames - 1 - i + j) * D.heads + head) * D.positionWords;
    for (let w = d.u32(0); w < D.positionWords; w++) {
      sum += std.dot(d.vec4f(layout.$.x[p + w]!), d.vec4f(layout.$.positions[offset + w]!));
    }
    return sum;
  };

  const kernel = tgpu.computeFn({
    in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationId },
    workgroupSize: [WORKGROUP_SIZE],
  })(({ wid, lid }) => {
    'use gpu';
    const D = layout.$.dims;
    const row = flatWorkgroupId(wid);
    // Past 65535 rows the grid is 2-D, and its last row runs past the end.
    if (row >= D.heads * D.frames) return;
    const head = std.intdiv(row, D.frames);
    const i = row % D.frames;
    const tid = lid.x;

    // This thread's running (max, sum). A new max rescales the sum so far.
    let m = d.f32(NEG_FLT_MAX);
    let s = d.f32(0);
    for (let j = tid; j < D.frames; j += WORKGROUP_SIZE) {
      const v = score(head, i, j);
      const mNew = std.max(m, v);
      s = s * std.exp(m - mNew) + std.exp(v - mNew);
      m = mNew;
    }
    const stats = treeMaxSum(m, s, tid);
    for (let j = tid; j < D.frames; j += WORKGROUP_SIZE) {
      layout.$.out[row * D.frames + j] = store(std.exp(score(head, i, j) - stats.x) / stats.y);
    }
  });
  return { layout, kernel };
}

const ValuesDims = d.struct({ frames: d.u32, heads: d.u32, valueWords: d.u32 });

function makeValuesVariant(elem: Elem) {
  const layout = tgpu.bindGroupLayout({
    weights: { storage: d.arrayOf(elem.scalar), access: 'readonly' },
    v: { storage: d.arrayOf(elem.vec4), access: 'readonly' },
    out: { storage: d.arrayOf(elem.vec4), access: 'mutable' },
    dims: { uniform: ValuesDims },
  });
  const store = elem.vec4;
  const kernel = tgpu.computeFn({
    in: { gid: d.builtin.globalInvocationId },
    workgroupSize: [WORKGROUP_SIZE],
  })(({ gid }) => {
    'use gpu';
    const D = layout.$.dims;
    const idx = flatIndex(gid);
    const rowWords = D.heads * D.valueWords;
    if (idx >= D.frames * rowWords) return;
    const i = std.intdiv(idx, rowWords);
    const word = idx % rowWords;
    const weightRow = (std.intdiv(word, D.valueWords) * D.frames + i) * D.frames;
    let acc = d.vec4f();
    for (let j = d.u32(0); j < D.frames; j++) {
      acc += d.f32(layout.$.weights[weightRow + j]!) * d.vec4f(layout.$.v[j * rowWords + word]!);
    }
    layout.$.out[idx] = store(acc);
  });
  return { layout, kernel };
}

const weightsVariants = new Map<string, ReturnType<typeof makeWeightsVariant>>();
function weightsVariant(elem: Elem): ReturnType<typeof makeWeightsVariant> {
  let v = weightsVariants.get(elem.key);
  if (!v) {
    v = makeWeightsVariant(elem);
    weightsVariants.set(elem.key, v);
  }
  return v;
}

const valuesVariants = new Map<string, ReturnType<typeof makeValuesVariant>>();
function valuesVariant(elem: Elem): ReturnType<typeof makeValuesVariant> {
  let v = valuesVariants.get(elem.key);
  if (!v) {
    v = makeValuesVariant(elem);
    valuesVariants.set(elem.key, v);
  }
  return v;
}

export function createRelativeAttentionWeightsPipeline(root: TgpuRoot, elem: Elem) {
  return root.createComputePipeline({ compute: weightsVariant(elem).kernel });
}

export function createApplyAttentionWeightsPipeline(root: TgpuRoot, elem: Elem) {
  return root.createComputePipeline({ compute: valuesVariant(elem).kernel });
}

/** The weights of `heads` heads over `frames` frames, a workgroup per row. */
export function relativeAttentionWeightsHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createRelativeAttentionWeightsPipeline>,
  args: { frames: number; heads: number; queryDim: number; positionDim: number },
  buffers: { x: FloatBuffer; positions: FloatBuffer; out: FloatBuffer },
  elem: Elem,
): KernelHandle {
  const { frames, heads, queryDim, positionDim } = args;
  const dims = cachedUniform(root, WeightsDims, {
    frames,
    heads,
    queryWords: queryDim / 4,
    positionWords: positionDim / 4,
  });
  const bindGroup = cachedBindGroup(root, weightsVariant(elem).layout, { ...buffers, dims });
  return makeHandle(pipeline, 'relativeAttentionWeights', bindGroup, heads * frames);
}

/** The weights applied to the values of `heads` heads of `valueDim`. */
export function applyAttentionWeightsHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createApplyAttentionWeightsPipeline>,
  args: { frames: number; heads: number; valueDim: number },
  buffers: { weights: FloatBuffer; v: FloatBuffer; out: FloatBuffer },
  elem: Elem,
): KernelHandle {
  const { frames, heads } = args;
  const valueWords = args.valueDim / 4;
  const dims = cachedUniform(root, ValuesDims, { frames, heads, valueWords });
  const bindGroup = cachedBindGroup(root, valuesVariant(elem).layout, { ...buffers, dims });
  return makeHandle(
    pipeline,
    'applyAttentionWeights',
    bindGroup,
    Math.ceil((frames * heads * valueWords) / WORKGROUP_SIZE),
  );
}
