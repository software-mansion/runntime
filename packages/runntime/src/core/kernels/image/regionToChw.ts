/** GPU image input from a turned square of a texture: the square is
 *  resampled into the model input and written as RGB CHW f32, 0 to 1 or in
 *  the range the model reads. A model
 *  that reads a crop around something found earlier, such as a hand, takes
 *  its input from here. */

import tgpu, { d, std } from 'typegpu';
import type { TgpuRoot } from 'typegpu';
import { flatIndex, WORKGROUP_SIZE, type F32Buffer, type U32Buffer } from '../common.ts';
import { compilePipelines } from '../../gpu/asyncCompile.ts';
import { cachedBindGroup } from '../../gpu/dispatchCache.ts';
import { externalLayout, externalSource, textureLayout, textureSource } from './imageToChw.ts';

/** A square of an image: its centre and side in image pixels, and its turn
 *  in radians, clockwise on screen. */
export interface ImageRegion {
  readonly xCenter: number;
  readonly yCenter: number;
  readonly size: number;
  readonly rotation: number;
}

/** What a pixel of the square that lies outside the image is: 0, or the
 *  image's nearest pixel, its edge repeated outwards. */
export type RegionOutside = 'zero' | 'edge';

/** `across` and `down` are the image pixels one output pixel covers, along
 *  the output's rows and columns. With `wholeImage` set the three are
 *  ignored: the square is the smallest upright one around the whole image.
 *  `repeatEdge` is 1 for RegionOutside 'edge'. A texel's [0, 1] value `v`
 *  is written as `v * scale + shift`. */
const Params = d.struct({
  outSize: d.u32,
  wholeImage: d.u32,
  repeatEdge: d.u32,
  scale: d.f32,
  shift: d.f32,
  center: d.vec2f,
  across: d.vec2f,
  down: d.vec2f,
});

const ioLayout = tgpu.bindGroupLayout({
  out: { storage: d.arrayOf(d.f32), access: 'mutable' },
  size: { storage: d.arrayOf(d.u32), access: 'mutable' },
  params: { uniform: Params },
});

const makeRegionToChwKernel = (source: typeof textureSource) =>
  tgpu.computeFn({
    in: { gid: d.builtin.globalInvocationId },
    workgroupSize: [WORKGROUP_SIZE],
  })(({ gid }) => {
    'use gpu';
    const P = ioLayout.$.params;
    const idx = flatIndex(gid);
    const pixels = P.outSize * P.outSize;
    if (idx >= pixels) {
      return;
    }
    const srcSize = source.size();
    if (idx === 0) {
      ioLayout.$.size[0] = srcSize.x;
      ioLayout.$.size[1] = srcSize.y;
    }
    const img = d.vec2f(srcSize);
    let center = d.vec2f(P.center);
    let across = d.vec2f(P.across);
    let down = d.vec2f(P.down);
    if (P.wholeImage === 1) {
      const step = std.max(img.x, img.y) / d.f32(P.outSize);
      center = img / 2;
      across = d.vec2f(step, 0);
      down = d.vec2f(0, step);
    }
    // This output pixel's centre, from the middle of the output.
    const half = d.f32(P.outSize) / 2;
    const column = d.f32(idx % P.outSize) + 0.5 - half;
    const row = d.f32(std.intdiv(idx, P.outSize)) + 0.5 - half;
    const s = center + across * column + down * row;
    let v = d.vec3f();
    if (P.repeatEdge === 1 || (s.x >= 0 && s.y >= 0 && s.x < img.x && s.y < img.y)) {
      // Half-pixel bilinear with clamped edges, as imageToChw samples. A
      // point outside the image has both its pixels clamped to the same one.
      const f = s - 0.5;
      const a = std.floor(f);
      const w = f - a;
      const last = d.vec2i(srcSize) - 1;
      const i0 = std.min(std.max(d.vec2i(a), d.vec2i()), last);
      const i1 = std.min(std.max(d.vec2i(a) + 1, d.vec2i()), last);
      const top = std.mix(source.load(i0).xyz, source.load(d.vec2i(i1.x, i0.y)).xyz, w.x);
      const bot = std.mix(source.load(d.vec2i(i0.x, i1.y)).xyz, source.load(i1).xyz, w.x);
      v = std.mix(top, bot, w.y);
    }
    v = v * P.scale + P.shift;
    ioLayout.$.out[idx] = v.x;
    ioLayout.$.out[pixels + idx] = v.y;
    ioLayout.$.out[2 * pixels + idx] = v.z;
  });

type Pipelines = {
  texture: ReturnType<TgpuRoot['createComputePipeline']>;
  external: ReturnType<TgpuRoot['createComputePipeline']>;
};

/** One pair of pipelines per device, shared by every crop on it. */
const pipelinesOf = new WeakMap<TgpuRoot, Pipelines>();

function pipelinesFor(root: TgpuRoot): Pipelines {
  let pipelines = pipelinesOf.get(root);
  if (!pipelines) {
    pipelines = {
      texture: root.createComputePipeline({ compute: makeRegionToChwKernel(textureSource) }),
      external: root.createComputePipeline({ compute: makeRegionToChwKernel(externalSource) }),
    };
    pipelinesOf.set(root, pipelines);
  }
  return pipelines;
}

/** Records passes that resample a square of a texture into a model input
 *  `outSize` wide and high. Pixels of the square outside the image are 0,
 *  or with `outside: 'edge'` the image's nearest pixel. `range` is what a
 *  texel's 0 and 1 are written as, `[0, 1]` by default; a pixel outside the
 *  image is a texel of 0. Each one holds its own region, so a submit that
 *  crops several squares takes one of these per square. */
export function createRegionToChw(
  root: TgpuRoot,
  outSize: number,
  {
    outside = 'zero',
    range = [0, 1],
  }: { outside?: RegionOutside; range?: readonly [number, number] } = {},
) {
  const pipelines = pipelinesFor(root);
  const repeatEdge = outside === 'edge' ? 1 : 0;
  const scale = range[1] - range[0];
  const shift = range[0];
  const params = root
    .createBuffer(Params, {
      outSize,
      wholeImage: 1,
      repeatEdge,
      scale,
      shift,
      center: d.vec2f(),
      across: d.vec2f(),
      down: d.vec2f(),
    })
    .$usage('uniform');
  // An external texture has no size on the CPU, so work that maps results
  // back onto the image reads it from here.
  const size: U32Buffer = root.createBuffer(d.arrayOf(d.u32, 2)).$usage('storage');
  return {
    /** Compiles both pipelines without blocking, for the load-time warm-up. */
    compile: (): Promise<void> => compilePipelines([pipelines.texture, pipelines.external]),
    /** `[width, height]` of the image the last encode() read, written by
     *  the pass that encode() records. */
    size,
    /** The square every recorded pass crops from the next submit on. Until
     *  the first call it is the smallest upright square around the whole
     *  image: the image scaled to fit, centred, with 0 or its edge around
     *  it. A pass reads the region when it runs, not when it is recorded,
     *  so call this right before the submit, with nothing awaited in
     *  between. */
    setRegion(region: ImageRegion): void {
      const step = region.size / outSize;
      const cos = Math.cos(region.rotation);
      const sin = Math.sin(region.rotation);
      params.write({
        outSize,
        wholeImage: 0,
        repeatEdge,
        scale,
        shift,
        center: d.vec2f(region.xCenter, region.yCenter),
        across: d.vec2f(cos * step, sin * step),
        down: d.vec2f(-sin * step, cos * step),
      });
    },
    /** Records the pass that resamples the square of `src` into `out`,
     *  `[3, outSize, outSize]` f32. Record at most one per submit. */
    encode(encoder: GPUCommandEncoder, src: GPUTexture | GPUExternalTexture, out: F32Buffer): void {
      const io = cachedBindGroup(root, ioLayout, { out, size, params });
      const workgroups = Math.ceil((outSize * outSize) / WORKGROUP_SIZE);
      const pass = encoder.beginComputePass();
      // A bind group per call: external textures expire every frame, and a
      // cache would keep every texture the caller ever passed alive.
      if ('format' in src) {
        const tex = root.createBindGroup(textureLayout, { src });
        pipelines.texture.with(pass).with(io).with(tex).dispatchWorkgroups(workgroups);
      } else {
        const ext = root.createBindGroup(externalLayout, { src });
        pipelines.external.with(pass).with(io).with(ext).dispatchWorkgroups(workgroups);
      }
      pass.end();
    },
    dispose(): void {
      params.destroy();
      size.destroy();
    },
  };
}
