/** RMSNorm in one dispatch: x · rsqrt(mean(x²) + eps) · weight. One
 *  workgroup per row. With a residual and an output scale it computes
 *  (residual + norm(x) · normScale) · scale, a post-norm block in the same
 *  dispatch.
 *  The weight is read at (row·cols + j) mod weightLen, so a weight longer
 *  than a row tiles across rows: per-head norms over a [T, heads·d] slab run
 *  as rows of d, each head with its own slice. The qkv variant runs rows
 *  that are the heads of fused q | k | v rows, rowGroups to a row: the first
 *  qGroups take `weight`, the next kGroups `kWeight`, the rest no weight.
 *
 *  Each thread sums x² over its share of the row, in vec4 when cols % 4 == 0.
 *  With subgroups the workgroup is one 32-lane subgroup and subgroupAdd adds
 *  up the row; without, a 64-thread tree in workgroup memory does. Sums in
 *  f32.
 *
 *  Based on webgpu-kernels/ai.onnx.RMSNormalization (norm-row-stats). */

import tgpu, { d, std } from 'typegpu';
import type { TgpuRoot } from 'typegpu';
import {
  type FloatBuffer,
  flatWorkgroupId,
  type KernelHandle,
  makeHandle,
  SUBGROUP_WIDTH,
  WORKGROUP_SIZE,
} from '../common.ts';
import { cachedBindGroup, cachedUniform } from '../../gpu/dispatchCache.ts';
import { type Elem, F32_ELEM } from '../elem.ts';

const Dims = d.struct({
  rows: d.u32,
  cols: d.u32,
  eps: d.f32,
  weightLen: d.u32,
  hasResidual: d.u32,
  outScale: d.f32,
  normScale: d.f32,
  rowGroups: d.u32,
  qGroups: d.u32,
  kGroups: d.u32,
});

const TREE_STRIDES = Array.from(
  { length: Math.log2(WORKGROUP_SIZE) },
  (_, level) => WORKGROUP_SIZE >> (level + 1),
);

const partial = tgpu.workgroupVar(d.arrayOf(d.f32, WORKGROUP_SIZE));

/** Workgroup sum through a fixed pairwise tree, so every run gives the same
 *  result. Every thread gets the total. */
export const treeSum = (v: number, tid: number): number => {
  'use gpu';
  partial.$[tid] = v;
  std.workgroupBarrier();
  for (const stride of tgpu.unroll(TREE_STRIDES)) {
    if (tid < stride) {
      partial.$[tid] = partial.$[tid]! + partial.$[tid + stride]!;
    }
    std.workgroupBarrier();
  }
  return partial.$[0]!;
};

// Built once with scalars and once with vec4s over the same buffers. Rows
// start on a vec4 boundary because cols % 4 == 0.
const makeLayout = <T extends Elem['scalar'] | Elem['vec4']>(t: T) =>
  tgpu.bindGroupLayout({
    x: { storage: d.arrayOf(t), access: 'readonly' },
    weight: { storage: d.arrayOf(t), access: 'readonly' },
    residual: { storage: d.arrayOf(t), access: 'readonly' }, // dead when hasResidual=0
    kWeight: { storage: d.arrayOf(t), access: 'readonly' }, // dead outside the qkv variant
    out: { storage: d.arrayOf(t), access: 'mutable' },
    dims: { uniform: Dims },
  });

interface Layouts {
  scalar: ReturnType<typeof makeLayout<Elem['scalar']>>;
  vec4: ReturnType<typeof makeLayout<Elem['vec4']>>;
}
const layoutsPerElem = new Map<string, Layouts>();
function layoutsFor(elem: Elem): Layouts {
  let l = layoutsPerElem.get(elem.key);
  if (!l) {
    l = { scalar: makeLayout(elem.scalar), vec4: makeLayout(elem.vec4) };
    layoutsPerElem.set(elem.key, l);
  }
  return l;
}

function makeVariant(elem: Elem, vec4: boolean, subgroups: boolean, qkv: boolean) {
  const { scalar: S, vec4: V } = layoutsFor(elem);
  const storeScalar = elem.scalar;
  const storeVec4 = elem.vec4;
  const wg = subgroups ? SUBGROUP_WIDTH : WORKGROUP_SIZE;
  const kernel = tgpu.computeFn({
    in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationId },
    workgroupSize: [wg],
  })(({ wid, lid }) => {
    'use gpu';
    // `vec4` is fixed per pipeline, so the shader uses only one layout.
    const D = vec4 ? V.$.dims : S.$.dims;
    const row = flatWorkgroupId(wid);
    // Past 65535 rows the grid is 2-D, and its last row runs past the end.
    if (row >= D.rows) return;
    const tid = lid.x;
    const words = D.cols >>> 2;

    let sumSq = d.f32(0);
    if (vec4) {
      const base = row * words;
      for (let i = tid; i < words; i += wg) {
        const v = d.vec4f(V.$.x[base + i]!);
        sumSq += std.dot(v, v);
      }
    } else {
      const base = row * D.cols;
      for (let j = tid; j < D.cols; j += wg) {
        const v = d.f32(S.$.x[base + j]!);
        sumSq += v * v;
      }
    }

    // Row total. The early return above is the same for the whole workgroup,
    // so the barriers and subgroup ops here are safe.
    const total = subgroups ? std.subgroupAdd(sumSq) : treeSum(sumSq, tid);
    const inv = std.inverseSqrt(total / d.f32(D.cols) + D.eps);

    // The weight of this row: 0 `weight`, 1 `kWeight`, 2 none.
    let which = d.u32(0);
    if (qkv) {
      const head = row % D.rowGroups;
      if (head >= D.qGroups + D.kGroups) {
        which = 2;
      } else if (head >= D.qGroups) {
        which = 1;
      }
    }

    if (vec4) {
      const base = row * words;
      const weightWords = D.weightLen >>> 2;
      for (let i = tid; i < words; i += wg) {
        // One expression, weight read inline: holding the weight in a
        // variable first changes the rounding by an ulp on Metal.
        let v = d.vec4f(V.$.x[base + i]!) * inv * d.vec4f(V.$.weight[(base + i) % weightWords]!);
        if (qkv) {
          if (which === 1) {
            v = d.vec4f(V.$.x[base + i]!) * inv * d.vec4f(V.$.kWeight[(base + i) % weightWords]!);
          } else if (which === 2) {
            v = d.vec4f(V.$.x[base + i]!) * inv;
          }
        }
        v *= D.normScale;
        if (D.hasResidual > 0) {
          v += d.vec4f(V.$.residual[base + i]!);
        }
        V.$.out[base + i] = storeVec4(v * D.outScale);
      }
    } else {
      const base = row * D.cols;
      for (let j = tid; j < D.cols; j += wg) {
        let v = d.f32(S.$.x[base + j]!) * inv * d.f32(S.$.weight[(base + j) % D.weightLen]!);
        if (qkv) {
          if (which === 1) {
            v = d.f32(S.$.x[base + j]!) * inv * d.f32(S.$.kWeight[(base + j) % D.weightLen]!);
          } else if (which === 2) {
            v = d.f32(S.$.x[base + j]!) * inv;
          }
        }
        v *= D.normScale;
        if (D.hasResidual > 0) {
          v += d.f32(S.$.residual[base + j]!);
        }
        S.$.out[base + j] = storeScalar(v * D.outScale);
      }
    }
  });
  return { layout: vec4 ? V : S, kernel };
}

const variants = new Map<string, ReturnType<typeof makeVariant>>();
export function rmsNormVariant(
  elem: Elem,
  vec4: boolean,
  subgroups: boolean,
  qkv: boolean,
): ReturnType<typeof makeVariant> {
  const key = `${elem.key}:${vec4}:${subgroups}:${qkv}`;
  let v = variants.get(key);
  if (!v) {
    v = makeVariant(elem, vec4, subgroups, qkv);
    variants.set(key, v);
  }
  return v;
}

export function createRmsNormPipeline(
  root: TgpuRoot,
  elem: Elem = F32_ELEM,
  vec4 = false,
  subgroups = false,
  qkv = false,
) {
  return root.createComputePipeline({
    compute: rmsNormVariant(elem, vec4, subgroups, qkv).kernel,
  });
}

export function rmsNormHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createRmsNormPipeline>,
  args: {
    rows: number;
    cols: number;
    eps: number;
    weightLen: number;
    hasResidual: number;
    outScale: number;
    normScale: number;
    rowGroups: number;
    qGroups: number;
    kGroups: number;
    vec4: boolean;
    subgroups: boolean;
    qkv: boolean;
  },
  buffers: {
    x: FloatBuffer;
    weight: FloatBuffer;
    residual: FloatBuffer;
    kWeight: FloatBuffer;
    out: FloatBuffer;
  },
  elem: Elem = F32_ELEM,
): KernelHandle {
  const { rows, cols, eps, weightLen, hasResidual, outScale, normScale } = args;
  const { rowGroups, qGroups, kGroups } = args;
  const dims = cachedUniform(root, Dims, {
    rows,
    cols,
    eps,
    weightLen,
    hasResidual,
    outScale,
    normScale,
    rowGroups,
    qGroups,
    kGroups,
  });
  const { layout } = rmsNormVariant(elem, args.vec4, args.subgroups, args.qkv);
  const bindGroup = cachedBindGroup(root, layout, { ...buffers, dims });
  // One workgroup per row.
  return makeHandle(pipeline, 'rmsNorm', bindGroup, args.rows);
}
