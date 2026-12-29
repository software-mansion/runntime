/** BiasNorm, Zipformer's norm, over the last dim in one dispatch:
 *
 *      y[t, c] = x[t, c] · exp(logScale) / √(mean_c (x[t, c] − bias[c])²)
 *
 *  With a bypass it returns original + (y − original) · bypassScale[c]
 *  instead, how a Zipformer layer ends. Rows are multiples of 4 wide. One
 *  workgroup per row, whose threads each sum a share of it; a tree in
 *  workgroup memory adds the shares up. Sums in f32. */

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
import type { Elem } from '../elem.ts';
import { treeSum } from './rmsNorm.ts';

const Dims = d.struct({ rows: d.u32, words: d.u32 });

function makeVariant(elem: Elem, bypass: boolean) {
  const input = { storage: d.arrayOf(elem.vec4), access: 'readonly' } as const;
  const layout = tgpu.bindGroupLayout({
    x: input,
    bias: input,
    logScale: { storage: d.arrayOf(elem.scalar), access: 'readonly' }, // one value
    original: input, // dead without a bypass
    bypassScale: input, // dead without a bypass
    out: { storage: d.arrayOf(elem.vec4), access: 'mutable' },
    dims: { uniform: Dims },
  });
  const store = elem.vec4;
  const kernel = tgpu.computeFn({
    in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationId },
    workgroupSize: [WORKGROUP_SIZE],
  })(({ wid, lid }) => {
    'use gpu';
    const D = layout.$.dims;
    const row = flatWorkgroupId(wid);
    // Past 65535 rows the grid is 2-D, and its last row runs past the end.
    if (row >= D.rows) return;
    const base = row * D.words;

    let sumSq = d.f32(0);
    for (let i = lid.x; i < D.words; i += WORKGROUP_SIZE) {
      const v = d.vec4f(layout.$.x[base + i]!) - d.vec4f(layout.$.bias[i]!);
      sumSq += std.dot(v, v);
    }
    const mean = treeSum(sumSq, lid.x) / d.f32(D.words * 4);
    const scale = std.exp(d.f32(layout.$.logScale[0]!)) * std.inverseSqrt(mean);

    for (let i = lid.x; i < D.words; i += WORKGROUP_SIZE) {
      let y = d.vec4f(layout.$.x[base + i]!) * scale;
      if (bypass) {
        const original = d.vec4f(layout.$.original[base + i]!);
        y = original + (y - original) * d.vec4f(layout.$.bypassScale[i]!);
      }
      layout.$.out[base + i] = store(y);
    }
  });
  return { layout, kernel };
}

const variants = new Map<string, ReturnType<typeof makeVariant>>();
function variantFor(elem: Elem, bypass: boolean): ReturnType<typeof makeVariant> {
  const key = `${elem.key}:${bypass}`;
  let v = variants.get(key);
  if (!v) {
    v = makeVariant(elem, bypass);
    variants.set(key, v);
  }
  return v;
}

export function createBiasNormPipeline(root: TgpuRoot, elem: Elem, bypass: boolean) {
  return root.createComputePipeline({ compute: variantFor(elem, bypass).kernel });
}

/** One workgroup per row of `cols` columns, a multiple of 4. */
export function biasNormHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createBiasNormPipeline>,
  args: { rows: number; cols: number; bypass: boolean },
  buffers: {
    x: FloatBuffer;
    bias: FloatBuffer;
    logScale: FloatBuffer;
    original: FloatBuffer;
    bypassScale: FloatBuffer;
    out: FloatBuffer;
  },
  elem: Elem,
): KernelHandle {
  const { rows, cols, bypass } = args;
  const dims = cachedUniform(root, Dims, { rows, words: cols / 4 });
  const bindGroup = cachedBindGroup(root, variantFor(elem, bypass).layout, { ...buffers, dims });
  return makeHandle(pipeline, 'biasNorm', bindGroup, rows);
}
