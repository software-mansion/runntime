import tgpu, { d } from 'typegpu';
import { describe, expect, it, onTestFinished } from 'vitest';
import {
  createRegionToChw,
  type ImageRegion,
  type RegionOutside,
} from '../../../../src/core/kernels/image/regionToChw.ts';
import { expectClose, gpu } from '../../../gpu.ts';

const { root } = await gpu();

/** Deterministic RGBA bytes, alpha 255, so a failure reproduces. */
function randomRgba(w: number, h: number, seed: number): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(w * h * 4);
  let s = seed >>> 0;
  for (let i = 0; i < out.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = i % 4 === 3 ? 255 : s >>> 24;
  }
  return out;
}

/** The crop from the definition: output pixel (column, row) reads the image
 *  at the region's centre, moved by its distance from the output's middle
 *  along the region's turned axes, one output pixel being size / outSize
 *  image pixels. Without a region the square is the smallest upright one
 *  around the whole image. The image is sampled with half-pixel bilinear,
 *  edges clamped. Outside the image the output is 0, or with `outside`
 *  'edge' what the clamped sampling gives, the image's nearest pixel.
 *  Output is CHW, byte / 255. */
function cropRef(
  rgba: ArrayLike<number>,
  w: number,
  h: number,
  outSize: number,
  region: ImageRegion | undefined,
  outside: RegionOutside = 'zero',
): Float64Array {
  const { xCenter, yCenter, size, rotation } = region ?? {
    xCenter: w / 2,
    yCenter: h / 2,
    size: Math.max(w, h),
    rotation: 0,
  };
  const step = size / outSize;
  const cos = Math.cos(rotation);
  const sin = Math.sin(rotation);
  const at = (x: number, y: number, c: number) =>
    rgba[(Math.min(Math.max(y, 0), h - 1) * w + Math.min(Math.max(x, 0), w - 1)) * 4 + c]!;
  const pixels = outSize * outSize;
  const out = new Float64Array(3 * pixels);
  for (let row = 0; row < outSize; row++) {
    for (let column = 0; column < outSize; column++) {
      const along = (column + 0.5 - outSize / 2) * step;
      const down = (row + 0.5 - outSize / 2) * step;
      const sx = xCenter + along * cos - down * sin;
      const sy = yCenter + along * sin + down * cos;
      if (outside === 'zero' && !(sx >= 0 && sy >= 0 && sx < w && sy < h)) continue;
      const x0 = Math.floor(sx - 0.5);
      const y0 = Math.floor(sy - 0.5);
      const fx = sx - 0.5 - x0;
      const fy = sy - 0.5 - y0;
      for (let c = 0; c < 3; c++) {
        const top = at(x0, y0, c) * (1 - fx) + at(x0 + 1, y0, c) * fx;
        const bottom = at(x0, y0 + 1, c) * (1 - fx) + at(x0 + 1, y0 + 1, c) * fx;
        out[c * pixels + row * outSize + column] = (top * (1 - fy) + bottom * fy) / 255;
      }
    }
  }
  return out;
}

function sourceTexture(bytes: Uint8Array<ArrayBuffer>, w: number, h: number): GPUTexture {
  const texture = root.device.createTexture({
    size: [w, h],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  onTestFinished(() => texture.destroy());
  root.device.queue.writeTexture({ texture }, bytes, { bytesPerRow: w * 4 }, [w, h]);
  return texture;
}

function externalTexture(bytes: Uint8Array<ArrayBuffer>, w: number, h: number) {
  const canvas = new OffscreenCanvas(w, h);
  canvas.getContext('2d')!.putImageData(new ImageData(new Uint8ClampedArray(bytes), w, h), 0, 0);
  const frame = new VideoFrame(canvas, { timestamp: 0 });
  onTestFinished(() => frame.close());
  return root.device.importExternalTexture({ source: frame });
}

async function run(
  src: GPUTexture | GPUExternalTexture,
  outSize: number,
  region?: ImageRegion,
  outside?: RegionOutside,
) {
  const crop = createRegionToChw(root, outSize, { outside });
  const out = root.createBuffer(d.arrayOf(d.f32, 3 * outSize * outSize)).$usage('storage');
  onTestFinished(() => {
    crop.dispose();
    out.destroy();
  });
  const encoder = root.device.createCommandEncoder();
  crop.encode(encoder, src, out);
  if (region) crop.setRegion(region);
  root.device.queue.submit([encoder.finish()]);
  return { values: await out.read(), size: await crop.size.read() };
}

describe('regionToChw kernel', () => {
  it.each<{ name: string; w: number; h: number; outSize: number; region?: ImageRegion }>([
    // The whole image at its own size: each output pixel centre lands on one
    // image pixel, so this pins the orientation and the channel order.
    { name: 'the whole of a square image', w: 8, h: 8, outSize: 8 },
    // A wide image leaves rows of 0 above and below it, a tall one columns.
    { name: 'the whole of a wide image', w: 20, h: 10, outSize: 16 },
    { name: 'the whole of a tall image', w: 9, h: 17, outSize: 16 },
    { name: 'the whole of one pixel', w: 1, h: 1, outSize: 4 },
    // 13×13 = 169 pixels: not a multiple of the workgroup, so the tail
    // threads must write nothing.
    { name: 'an output that does not fill its last workgroup', w: 10, h: 10, outSize: 13 },
    {
      name: 'an upright square inside the image',
      w: 32,
      h: 24,
      outSize: 16,
      region: { xCenter: 14, yCenter: 11, size: 12, rotation: 0 },
    },
    {
      name: 'a square smaller than the output',
      w: 32,
      h: 24,
      outSize: 16,
      region: { xCenter: 20.5, yCenter: 9.25, size: 5, rotation: 0 },
    },
    {
      name: 'a square larger than the image',
      w: 12,
      h: 9,
      outSize: 16,
      region: { xCenter: 6, yCenter: 4.5, size: 40, rotation: 0 },
    },
    // A quarter turn clockwise: the crop's rows run down the image.
    {
      name: 'a square turned a quarter',
      w: 32,
      h: 24,
      outSize: 16,
      region: { xCenter: 16, yCenter: 12, size: 16, rotation: Math.PI / 2 },
    },
    {
      name: 'a square turned half way',
      w: 32,
      h: 24,
      outSize: 16,
      region: { xCenter: 16, yCenter: 12, size: 16, rotation: Math.PI },
    },
    {
      name: 'a square turned against the clock',
      w: 32,
      h: 24,
      outSize: 16,
      region: { xCenter: 13.5, yCenter: 10, size: 14, rotation: -0.7 },
    },
    // Turned over a corner: part of the square lies outside the image.
    {
      name: 'a turned square over a corner',
      w: 32,
      h: 24,
      outSize: 16,
      region: { xCenter: 2, yCenter: 3, size: 18, rotation: 1.1 },
    },
    {
      name: 'a square outside the image',
      w: 16,
      h: 16,
      outSize: 8,
      region: { xCenter: -40, yCenter: 60, size: 10, rotation: 0.3 },
    },
  ])('crops $name', async ({ w, h, outSize, region }) => {
    const bytes = randomRgba(w, h, w * 31 + h);
    const { values } = await run(sourceTexture(bytes, w, h), outSize, region);
    // A turned sample point carries the f32 error of the sine and cosine
    expectClose(values, cropRef(bytes, w, h, outSize, region), { atol: 1e-4, rtol: 1e-4 });
  });

  it.each<{ name: string; w: number; h: number; outSize: number; region?: ImageRegion }>([
    // Rows above and below a wide image repeat its first and last row.
    { name: 'around the whole of a wide image', w: 20, h: 10, outSize: 16 },
    {
      name: 'around an image smaller than the square',
      w: 12,
      h: 9,
      outSize: 16,
      region: { xCenter: 6, yCenter: 4.5, size: 40, rotation: 0 },
    },
    // Past a corner both coordinates clamp: the corner pixel fills the rest.
    {
      name: 'past a corner under a turned square',
      w: 32,
      h: 24,
      outSize: 16,
      region: { xCenter: 2, yCenter: 3, size: 18, rotation: 1.1 },
    },
    {
      name: 'for a square outside the image',
      w: 16,
      h: 16,
      outSize: 8,
      region: { xCenter: -40, yCenter: 60, size: 10, rotation: 0.3 },
    },
  ])("repeats the image's edge $name", async ({ w, h, outSize, region }) => {
    const bytes = randomRgba(w, h, w * 31 + h);
    const { values } = await run(sourceTexture(bytes, w, h), outSize, region, 'edge');
    expectClose(values, cropRef(bytes, w, h, outSize, region, 'edge'), { atol: 1e-4, rtol: 1e-4 });
  });

  it('repeats the edge of an external texture', async () => {
    const [w, h] = [24, 16];
    const bytes = randomRgba(w, h, 6);
    const region = { xCenter: 20, yCenter: 3, size: 20, rotation: -0.5 };
    const { values } = await run(externalTexture(bytes, w, h), 16, region, 'edge');
    // One byte of error, as in the case below.
    expectClose(values, cropRef(bytes, w, h, 16, region, 'edge'), { atol: 1.01 / 255, rtol: 0 });
  });

  it('crops an external texture', async () => {
    const [w, h] = [24, 16];
    const bytes = randomRgba(w, h, 5);
    const region = { xCenter: 11, yCenter: 8, size: 12, rotation: 0.4 };
    const { values } = await run(externalTexture(bytes, w, h), 16, region);
    // The external texture path may go through a YUV or color conversion,
    // so allow one byte of error.
    expectClose(values, cropRef(bytes, w, h, 16, region), { atol: 1.01 / 255, rtol: 0 });
  });

  // Work after the crop maps results back onto the image and reads its size
  // from here: an external texture has none on the CPU.
  it.each([
    { name: 'a texture', external: false },
    { name: 'an external texture', external: true },
  ])('writes the size of $name', async ({ external }) => {
    const [w, h] = [13, 7];
    const bytes = randomRgba(w, h, 2);
    const src = external ? externalTexture(bytes, w, h) : sourceTexture(bytes, w, h);
    const { size } = await run(src, 4);
    expect([...size]).toEqual([w, h]);
  });

  it('reads a GPU-written region between two crops in one submission', async () => {
    const [w, h] = [32, 24];
    const bytes = randomRgba(w, h, 7);
    const texture = sourceTexture(bytes, w, h);
    const crop = createRegionToChw(root, 8);
    const params = crop.params.as('mutable');
    const first = root.createBuffer(d.arrayOf(d.f32, 3 * 8 * 8)).$usage('storage');
    const second = root.createBuffer(d.arrayOf(d.f32, 3 * 8 * 8)).$usage('storage');
    onTestFinished(() => {
      first.destroy();
      second.destroy();
      crop.dispose();
    });
    const turn = root.createComputePipeline({
      compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
        'use gpu';
        params.$.wholeImage = 0;
        params.$.center = d.vec2f(20, 10);
        params.$.across = d.vec2f(0, 2);
        params.$.down = d.vec2f(-2, 0);
      }),
    });
    const encoder = root.device.createCommandEncoder();
    crop.encode(encoder, texture, first);
    const pass = encoder.beginComputePass();
    turn.with(pass).dispatchWorkgroups(1);
    pass.end();
    crop.encode(encoder, texture, second);
    root.device.queue.submit([encoder.finish()]);
    const region = { xCenter: 20, yCenter: 10, size: 16, rotation: Math.PI / 2 };
    expectClose(await first.read(), cropRef(bytes, w, h, 8, undefined));
    expectClose(await second.read(), cropRef(bytes, w, h, 8, region));
  });

  it('keeps one region per instance in a submit that crops two squares', async () => {
    const [w, h] = [32, 24];
    const bytes = randomRgba(w, h, 9);
    const texture = sourceTexture(bytes, w, h);
    const regions = [
      { xCenter: 8, yCenter: 8, size: 10, rotation: 0 },
      { xCenter: 22, yCenter: 14, size: 14, rotation: 0.9 },
    ];
    const crops = regions.map(() => createRegionToChw(root, 8));
    const outs = regions.map(() =>
      root.createBuffer(d.arrayOf(d.f32, 3 * 8 * 8)).$usage('storage'),
    );
    onTestFinished(() => {
      for (const crop of crops) crop.dispose();
      for (const out of outs) out.destroy();
    });
    const encoder = root.device.createCommandEncoder();
    regions.forEach((region, i) => {
      crops[i]!.encode(encoder, texture, outs[i]!);
      crops[i]!.setRegion(region);
    });
    root.device.queue.submit([encoder.finish()]);
    for (const [i, region] of regions.entries()) {
      expectClose(await outs[i]!.read(), cropRef(bytes, w, h, 8, region), {
        atol: 1e-4,
        rtol: 1e-4,
      });
    }
  });

  // A caller that records a frame's pass while its texture is alive and
  // submits after the frame before it: each submit crops its own region.
  it('crops the region set before each submit when two passes are recorded first', async () => {
    const [w, h] = [32, 24];
    const bytes = randomRgba(w, h, 4);
    const texture = sourceTexture(bytes, w, h);
    const regions = [
      { xCenter: 8, yCenter: 8, size: 10, rotation: 0 },
      { xCenter: 22, yCenter: 14, size: 14, rotation: 0.9 },
    ];
    const crop = createRegionToChw(root, 8);
    const outs = regions.map(() =>
      root.createBuffer(d.arrayOf(d.f32, 3 * 8 * 8)).$usage('storage'),
    );
    onTestFinished(() => {
      crop.dispose();
      for (const out of outs) out.destroy();
    });
    const recorded = outs.map((out) => {
      const encoder = root.device.createCommandEncoder();
      crop.encode(encoder, texture, out);
      return encoder.finish();
    });
    for (const [i, region] of regions.entries()) {
      crop.setRegion(region);
      root.device.queue.submit([recorded[i]!]);
    }
    for (const [i, region] of regions.entries()) {
      expectClose(await outs[i]!.read(), cropRef(bytes, w, h, 8, region), {
        atol: 1e-4,
        rtol: 1e-4,
      });
    }
  });
});
