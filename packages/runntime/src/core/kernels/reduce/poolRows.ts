/** A weighted sum over each run of R rows, in one dispatch:
 *
 *      out[i, c] = Σ_r weights[r] · x[min(i · R + r, rows − 1), c]
 *
 *  A last run that x does not fill repeats the last row. One thread per
 *  output element. Sums in f32. */

import tgpu, { d, std } from 'typegpu';
import type { TgpuRoot } from 'typegpu';
import { cachedBindGroup, cachedUniform } from '../../gpu/dispatchCache.ts';
import {
  type FloatBuffer,
  flatIndex,
  type KernelHandle,
  makeHandle,
  WORKGROUP_SIZE,
} from '../common.ts';
import type { Elem } from '../elem.ts';

const Dims = d.struct({ rows: d.u32, cols: d.u32, run: d.u32, total: d.u32 });

function makeVariant(elem: Elem) {
  const input = { storage: d.arrayOf(elem.scalar), access: 'readonly' } as const;
  const layout = tgpu.bindGroupLayout({
    x: input,
    weights: input,
    out: { storage: d.arrayOf(elem.scalar), access: 'mutable' },
    dims: { uniform: Dims },
  });
  const store = elem.scalar;
  const kernel = tgpu.computeFn({
    in: { gid: d.builtin.globalInvocationId },
    workgroupSize: [WORKGROUP_SIZE],
  })(({ gid }) => {
    'use gpu';
    const D = layout.$.dims;
    const idx = flatIndex(gid);
    if (idx >= D.total) return;
    const first = std.intdiv(idx, D.cols) * D.run;
    const c = idx % D.cols;
    let acc = d.f32(0);
    for (let r = d.u32(0); r < D.run; r++) {
      const row = std.min(first + r, D.rows - 1);
      acc += d.f32(layout.$.weights[r]!) * d.f32(layout.$.x[row * D.cols + c]!);
    }
    layout.$.out[idx] = store(acc);
  });
  return { layout, kernel };
}

const variants = new Map<string, ReturnType<typeof makeVariant>>();
function variantFor(elem: Elem): ReturnType<typeof makeVariant> {
  let v = variants.get(elem.key);
  if (!v) {
    v = makeVariant(elem);
    variants.set(elem.key, v);
  }
  return v;
}

export function createPoolRowsPipeline(root: TgpuRoot, elem: Elem) {
  return root.createComputePipeline({ compute: variantFor(elem).kernel });
}

/** Pools `rows` rows of `cols` columns in runs of `run`. */
export function poolRowsHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createPoolRowsPipeline>,
  args: { rows: number; cols: number; run: number },
  buffers: { x: FloatBuffer; weights: FloatBuffer; out: FloatBuffer },
  elem: Elem,
): KernelHandle {
  const { rows, cols, run } = args;
  const total = Math.ceil(rows / run) * cols;
  const dims = cachedUniform(root, Dims, { rows, cols, run, total });
  const bindGroup = cachedBindGroup(root, variantFor(elem).layout, { ...buffers, dims });
  return makeHandle(pipeline, 'poolRows', bindGroup, Math.ceil(total / WORKGROUP_SIZE));
}
