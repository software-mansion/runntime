/** The convolution module of a causal-trained Zipformer, time-major, in one
 *  dispatch: a GLU, a causal and a centred depthwise conv over the gated
 *  frames, their sum, SwooshR.
 *
 *      g[t, c]   = x[t, c] · σ(x[t, C + c])
 *      a[t, c]   = causalBias[c] + Σ_{k ≤ K/2} causal[k, c] · g[t − K/2 + k, c]
 *      b[t, c]   = bias[c] + Σ_{k < K} weight[k, c] · g[t − K/2 + k, c]
 *      out[t, c] = SwooshR(a[t, c] + b[t, c] · scale(t, c))
 *
 *  K is odd. x is [T, 2C], causal tap-major [K/2 + 1, C], weight [K, C].
 *  Frames outside [0, T) count as 0. scale is 1 plus edgeScale[t] in the first
 *  K frames and edgeScale[2K − T + t] in the last K, edgeScale being [2K, C];
 *  a frame in both takes both. One thread per (frame, 4 channels), which
 *  recomputes g at each tap. Sums in f32. */

import tgpu, { d, std } from 'typegpu';
import type { TgpuRoot } from 'typegpu';
import { cachedBindGroup, cachedUniform } from '../../gpu/dispatchCache.ts';
import { swooshRAct } from '../activations.ts';
import {
  type FloatBuffer,
  flatIndex,
  type KernelHandle,
  makeHandle,
  WORKGROUP_SIZE,
} from '../common.ts';
import type { Elem } from '../elem.ts';

const Dims = d.struct({ rows: d.u32, words: d.u32, kernel: d.u32 });

function makeVariant(elem: Elem) {
  const input = { storage: d.arrayOf(elem.vec4), access: 'readonly' } as const;
  const layout = tgpu.bindGroupLayout({
    x: input,
    causal: input,
    causalBias: input,
    weight: input,
    bias: input,
    edgeScale: input,
    out: { storage: d.arrayOf(elem.vec4), access: 'mutable' },
    dims: { uniform: Dims },
  });
  const store = elem.vec4;
  const kernel = tgpu.computeFn({
    in: { gid: d.builtin.globalInvocationId },
    workgroupSize: [WORKGROUP_SIZE],
  })(({ gid }) => {
    'use gpu';
    const D = layout.$.dims;
    const idx = flatIndex(gid);
    if (idx >= D.rows * D.words) return;
    const t = std.intdiv(idx, D.words);
    const c = idx % D.words;
    const half = D.kernel >>> 1;

    let causalSum = d.vec4f(layout.$.causalBias[c]!);
    let sum = d.vec4f(layout.$.bias[c]!);
    for (let k = d.u32(0); k < D.kernel; k++) {
      // Source frame plus K/2, so u32 never underflows.
      const shifted = t + k;
      if (shifted >= half && shifted < D.rows + half) {
        const src = (shifted - half) * 2 * D.words + c;
        const gate = d.vec4f(layout.$.x[src + D.words]!);
        const g = d.vec4f(layout.$.x[src]!) / (d.vec4f(1) + std.exp(-gate));
        sum += d.vec4f(layout.$.weight[k * D.words + c]!) * g;
        if (k <= half) {
          causalSum += d.vec4f(layout.$.causal[k * D.words + c]!) * g;
        }
      }
    }

    let scale = d.vec4f(1);
    if (t < D.kernel) {
      scale += d.vec4f(layout.$.edgeScale[t * D.words + c]!);
    }
    if (t + D.kernel >= D.rows) {
      scale += d.vec4f(layout.$.edgeScale[(t + 2 * D.kernel - D.rows) * D.words + c]!);
    }
    layout.$.out[idx] = store(swooshRAct(causalSum + sum * scale));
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

export function createGluChunkwiseConv1dPipeline(root: TgpuRoot, elem: Elem) {
  return root.createComputePipeline({ compute: variantFor(elem).kernel });
}

/** One dispatch over `rows` frames of `channels` channels, a multiple of 4. */
export function gluChunkwiseConv1dHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createGluChunkwiseConv1dPipeline>,
  args: { rows: number; channels: number; kernel: number },
  buffers: {
    x: FloatBuffer;
    causal: FloatBuffer;
    causalBias: FloatBuffer;
    weight: FloatBuffer;
    bias: FloatBuffer;
    edgeScale: FloatBuffer;
    out: FloatBuffer;
  },
  elem: Elem,
): KernelHandle {
  const { rows, kernel } = args;
  const words = args.channels / 4;
  const dims = cachedUniform(root, Dims, { rows, words, kernel });
  const bindGroup = cachedBindGroup(root, variantFor(elem).layout, { ...buffers, dims });
  return makeHandle(
    pipeline,
    'gluChunkwiseConv1d',
    bindGroup,
    Math.ceil((rows * words) / WORKGROUP_SIZE),
  );
}
