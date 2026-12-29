/** torch.lerp with a weight per column:
 *  out[r, c] = a[r, c] + (b[r, c] − a[r, c]) · weight[c]. One thread per
 *  element, in f32. */

import tgpu, { d } from 'typegpu';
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

const Dims = d.struct({ total: d.u32, cols: d.u32 });

function makeVariant(elem: Elem) {
  const input = { storage: d.arrayOf(elem.scalar), access: 'readonly' } as const;
  const layout = tgpu.bindGroupLayout({
    a: input,
    b: input,
    weight: input,
    out: { storage: d.arrayOf(elem.scalar), access: 'mutable' },
    dims: { uniform: Dims },
  });
  const store = elem.scalar;
  const kernel = tgpu.computeFn({
    in: { gid: d.builtin.globalInvocationId },
    workgroupSize: [WORKGROUP_SIZE],
  })(({ gid }) => {
    'use gpu';
    const i = flatIndex(gid);
    if (i >= layout.$.dims.total) return;
    const a = d.f32(layout.$.a[i]!);
    const weight = d.f32(layout.$.weight[i % layout.$.dims.cols]!);
    layout.$.out[i] = store(a + (d.f32(layout.$.b[i]!) - a) * weight);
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

export function createLerpPipeline(root: TgpuRoot, elem: Elem) {
  return root.createComputePipeline({ compute: variantFor(elem).kernel });
}

export function lerpHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createLerpPipeline>,
  args: { total: number; cols: number },
  buffers: { a: FloatBuffer; b: FloatBuffer; weight: FloatBuffer; out: FloatBuffer },
  elem: Elem,
): KernelHandle {
  const dims = cachedUniform(root, Dims, args);
  const bindGroup = cachedBindGroup(root, variantFor(elem).layout, { ...buffers, dims });
  return makeHandle(pipeline, 'lerp', bindGroup, Math.ceil(args.total / WORKGROUP_SIZE));
}
