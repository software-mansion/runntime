import tgpu, { d, std } from 'typegpu';
import type { TgpuRoot } from 'typegpu';
import { cachedBindGroup, cachedUniform } from '../../gpu/dispatchCache.ts';
import {
  type FloatBuffer,
  flatWorkgroupId,
  type KernelHandle,
  makeHandle,
  WORKGROUP_SIZE,
} from '../common.ts';
import { type Elem, F32_ELEM } from '../elem.ts';

/** Fused LayerNorm in one dispatch, with torch's biased 1/N variance.
 *
 *  One workgroup per row: threads stride the columns and merge through two tree
 *  reductions — mean, then variance around it, avoiding the sumsq − mean²
 *  cancellation. The tree pairing is fixed, so results are deterministic per
 *  (cols, workgroup size).
 *
 *  The added-row pipeline adds the row of `addRow` starting at addRowOffset
 *  to each row of x as it is read, before the statistics. It is a pipeline
 *  of its own, so the plain one reads nothing more.
 *
 *  The rest rides the uniform, so one pipeline serves every width, eps and
 *  bias form. */

const Dims = d.struct({
  rows: d.u32,
  cols: d.u32,
  eps: d.f32,
  hasBias: d.u32,
  addRowOffset: d.u32,
});

const makeLayout = (elem: Elem) =>
  tgpu.bindGroupLayout({
    x: { storage: d.arrayOf(elem.scalar), access: 'readonly' },
    weight: { storage: d.arrayOf(elem.scalar), access: 'readonly' },
    bias: { storage: d.arrayOf(elem.scalar), access: 'readonly' }, // dead when hasBias=0
    addRow: { storage: d.arrayOf(elem.scalar), access: 'readonly' }, // dead in the plain pipeline
    out: { storage: d.arrayOf(elem.scalar), access: 'mutable' },
    dims: { uniform: Dims },
  });

const TREE_STRIDES = Array.from(
  { length: Math.log2(WORKGROUP_SIZE) },
  (_, level) => WORKGROUP_SIZE >> (level + 1),
);

const partial = tgpu.workgroupVar(d.arrayOf(d.f32, WORKGROUP_SIZE));

const layouts = new Map<string, ReturnType<typeof makeLayout>>();
function layoutFor(elem: Elem): ReturnType<typeof makeLayout> {
  let l = layouts.get(elem.key);
  if (!l) {
    l = makeLayout(elem);
    layouts.set(elem.key, l);
  }
  return l;
}

function makeVariant(elem: Elem, addRow: boolean) {
  const f16 = elem.key === 'f16';
  const L = layoutFor(elem);
  /** x[base + j] in f32, plus the added row's column j in the added-row pipeline. */
  const readX = (base: number, j: number): number => {
    'use gpu';
    let v = d.f32(L.$.x[base + j]!);
    if (addRow) {
      v += d.f32(L.$.addRow[L.$.dims.addRowOffset + j]!);
    }
    return v;
  };
  const kernel = tgpu.computeFn({
    in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationId },
    workgroupSize: [WORKGROUP_SIZE],
  })(({ wid, lid }) => {
    'use gpu';
    const D = L.$.dims;
    const row = flatWorkgroupId(wid); // one workgroup per row — dispatch count is rows
    // Past 65535 rows the grid is 2-D and its last column runs past the end;
    // those workgroups must not write (clamped OOB stores land on the last row).
    if (row >= D.rows) return;
    const tid = lid.x;
    const base = row * D.cols;

    // Row sum: threads stride the columns, partials merge through a fixed
    // pairwise tree (barriers sit in uniform control flow — the stride loop
    // bound is workgroup-uniform).
    let sum = d.f32(0);
    for (let j = tid; j < D.cols; j += WORKGROUP_SIZE) {
      sum += readX(base, j);
    }
    partial.$[tid] = sum;
    std.workgroupBarrier();
    for (const stride of tgpu.unroll(TREE_STRIDES)) {
      if (tid < stride) {
        partial.$[tid] = partial.$[tid]! + partial.$[tid + stride]!;
      }
      std.workgroupBarrier();
    }
    const m = partial.$[0]! / d.f32(D.cols);
    // Every thread has read partial[0]; barrier before the next round's writes.
    std.workgroupBarrier();

    // Biased variance around the mean, same tree.
    let vs = d.f32(0);
    for (let j = tid; j < D.cols; j += WORKGROUP_SIZE) {
      const c = readX(base, j) - m;
      vs += c * c;
    }
    partial.$[tid] = vs;
    std.workgroupBarrier();
    for (const stride of tgpu.unroll(TREE_STRIDES)) {
      if (tid < stride) {
        partial.$[tid] = partial.$[tid]! + partial.$[tid + stride]!;
      }
      std.workgroupBarrier();
    }
    const inv = std.inverseSqrt(partial.$[0]! / d.f32(D.cols) + D.eps);

    // Normalize: threads stride the columns again (x is L1-hot by now).
    for (let j = tid; j < D.cols; j += WORKGROUP_SIZE) {
      let v = (readX(base, j) - m) * inv * d.f32(L.$.weight[j]!);
      if (D.hasBias > 0) {
        v += d.f32(L.$.bias[j]!);
      }
      if (f16) {
        L.$.out[base + j] = d.f16(v);
      } else {
        L.$.out[base + j] = v;
      }
    }
  });
  return { layout: L, kernel };
}

const variants = new Map<string, ReturnType<typeof makeVariant>>();
export function layerNormVariant(elem: Elem, addRow = false): ReturnType<typeof makeVariant> {
  const key = `${elem.key}:${addRow}`;
  let v = variants.get(key);
  if (!v) {
    v = makeVariant(elem, addRow);
    variants.set(key, v);
  }
  return v;
}

export const layerNormLayout = layoutFor(F32_ELEM);

export function createLayerNormPipeline(root: TgpuRoot, elem: Elem = F32_ELEM, addRow = false) {
  return root.createComputePipeline({ compute: layerNormVariant(elem, addRow).kernel });
}

export function layerNormHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createLayerNormPipeline>,
  args: {
    rows: number;
    cols: number;
    eps: number;
    hasBias: number;
    addRowOffset: number;
  },
  buffers: {
    x: FloatBuffer;
    weight: FloatBuffer;
    bias: FloatBuffer;
    addRow: FloatBuffer;
    out: FloatBuffer;
  },
  elem: Elem = F32_ELEM,
): KernelHandle {
  const dims = cachedUniform(root, Dims, args);
  const bindGroup = cachedBindGroup(root, layoutFor(elem), { ...buffers, dims });
  // One workgroup per row — not one thread.
  return makeHandle(pipeline, 'layerNorm', bindGroup, args.rows);
}
