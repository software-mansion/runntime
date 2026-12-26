/** Synthetic weights isolate crop, projection, tracking and GPU ownership.
 *  Red finds a face and green controls its presence in the crop. */
import tgpu, { d } from 'typegpu';
import { expect, it, onTestFinished, vi } from 'vitest';
import { nn } from '../../../../src/core/internal.ts';
import { FaceModel } from '../../../../src/zoo/face/model.ts';
import { createFaceTracker, imageBuffer, type FaceTracker } from '../../../../src/zoo/index.ts';
import { buffersSince, expectClose, gpu, liveBuffers, requireFeature } from '../../../gpu.ts';
import { tensorsFile } from '../../randomWeights.ts';
import { rgbaTexture } from './images.ts';

const { root } = await gpu();
const { device } = root;
const WIDTH = 256;
const HEIGHT = 128;

function frame(red: boolean, green: boolean) {
  const pixels = new Uint8Array(WIDTH * HEIGHT * 4);
  for (let i = 0; i < WIDTH * HEIGHT; i++) {
    const x = i % WIDTH;
    const y = Math.floor(i / WIDTH);
    // One active stride-16 cell centred on (56,56) in the 128-square letterbox.
    pixels[4 * i] = red && x >= 96 && x < 128 && y >= 32 && y < 64 ? 255 : 0;
    pixels[4 * i + 1] = green ? 255 : 0;
    pixels[4 * i + 3] = 255;
  }
  return pixels;
}

function weights() {
  const model = new FaceModel();
  // Two overlapping boxes of equal score, four detector pixels apart.
  // Eyes point down, turning the crop clockwise through 90 degrees.
  const bias: Record<string, (i: number) => number> = {
    'detector.stem.weight': (i) => (i === 12 ? 1 : 0),
    'detector.fineScore.bias': () => -8,
    'detector.coarseScore.bias': () => -4,
    'detector.coarseScore.weight': (i) => (i === 0 || i === 96 ? 8 : 0),
    'detector.coarseBox.bias': (i) => [i >= 16 ? 4 : 0, 0, 32, 32, 0, -5, 0, 5][i % 16] ?? 0,
    'landmarks.stem.weight': (i) => (i === 13 ? 1 : 0),
    'landmarks.presence.weight': (i) => (i === 0 ? 8 : 0),
    'landmarks.presence.bias': () => -4,
    'landmarks.points.bias': (i) => {
      const id = Math.floor(i / 3);
      const x = id === 1 ? 160 : id === 33 ? 64 : id === 263 ? 192 : 128;
      return [x, 128, -8][i % 3]!;
    },
    // The f32 mixer's ReLU must pass 2^17 through unchanged. The next
    // projection scales it down to a logit of 2 for expression 38.
    'blendshapes.blocks.7.up.bias': (i) => (i === 0 ? 2 ** 17 : 0),
    'blendshapes.blocks.7.down.weight': (i) => (i === 0 ? 2 ** -16 : 0),
    'blendshapes.scores.weight': (i) => (i === 38 * 64 ? 1 : 0),
  };
  const shapes = new Map<string, number[]>();
  for (const [name, layer] of model.namedModules()) {
    if (layer instanceof nn.Conv2d) {
      const { kernelSize: k, groups = 1 } = layer.opts;
      const side = typeof k === 'number' ? k : k[0];
      shapes.set(name + '.weight', [layer.outChannels, layer.inChannels / groups, side, side]);
    }
    if (layer instanceof nn.Linear)
      shapes.set(name + '.weight', [layer.outFeatures, layer.inFeatures]);
  }
  const tensors = [...model.namedParameters()].map(([name, param]) => {
    const shape = shapes.get(name) ?? [...param.shape.dims!];
    const data = new Float32Array(shape.reduce((a, b) => a * b));
    const fill = bias[name];
    if (fill) for (let i = 0; i < data.length; i++) data[i] = fill(i);
    return { name, shape, data };
  });
  model.dispose();
  return tensorsFile(tensors);
}

async function tracker() {
  const runner = await createFaceTracker({ modelPath: weights() });
  onTestFinished(() => runner.dispose());
  return runner;
}

function result(runner: FaceTracker) {
  const buffer = root.createBuffer(runner.schemas.output).$usage('storage');
  onTestFinished(() => buffer.destroy());
  return buffer;
}

it('projects from the weighted box, follows the mesh, loses it and reacquires', async (ctx) => {
  requireFeature(ctx, root, 'shader-f16');
  const runner = await tracker();
  const first = imageBuffer(frame(true, true), WIDTH, HEIGHT);
  const green = imageBuffer(frame(false, true), WIDTH, HEIGHT);
  const blank = imageBuffer(new Uint8Array(WIDTH * HEIGHT), WIDTH, HEIGHT, 'gray');
  const [a, b, lost, none, again] = await Promise.all(
    [first, green, blank, green, first].map((f) => runner.trackFace(f)),
  );
  // Midpoint (58,56) maps to (116,48), side 96. The nose is 32/256
  // along the turned x axis. The mesh spans half the crop, so the next side is 72.
  expect(a?.landmarks).toHaveLength(478);
  expect(a?.landmarks[1]).toEqual({ x: 116, y: 60, z: -3 });
  expect(b?.landmarks[1]).toEqual({ x: 116, y: 57, z: -2.25 });
  expectClose(
    [a!.presence, a!.blendshapes.mouthPucker],
    [1 / (1 + Math.exp(-4)), 1 / (1 + Math.exp(-2))],
  );
  expect(lost).toBeNull();
  expect(none).toBeNull();
  expect(again).toEqual(a);
  runner.reset();
  expect(await runner.trackFace(green)).toBeNull();
});

it('applies each frame’s thresholds to CPU calls and frames in one encoder', async (ctx) => {
  requireFeature(ctx, root, 'shader-f16');
  const runner = await tracker();
  const first = frame(true, true);
  const green = frame(false, true);
  // Both scores are sigmoid(4) ≈ 0.982014. The two presence cutoffs
  // straddle the score but would round to the same f16 value.
  const frames = [
    [first, { detectionThreshold: 0.99 }, false],
    [first, {}, true],
    [green, { detectionThreshold: 1, presenceThreshold: 0.98199 }, true],
    [green, { presenceThreshold: 0.98203 }, false],
    [green, {}, false],
    [first, {}, true],
  ] as const;
  const faces = await Promise.all(
    frames.map(([pixels, options]) =>
      runner.trackFace(imageBuffer(pixels, WIDTH, HEIGHT), options),
    ),
  );
  const expected = frames.map(([, , found]) => found);
  expect(faces.map(Boolean)).toEqual(expected);

  runner.reset();
  const encoder = device.createCommandEncoder();
  const targets = frames.map(([pixels, options]) => {
    const source = rgbaTexture(root, pixels, WIDTH, HEIGHT);
    const target = result(runner);
    runner.encodeTrackFace({ source, target, encoder, ...options });
    return target;
  });
  device.queue.submit([encoder.finish()]);
  const results = await Promise.all(targets.map((target) => target.read()));
  expect(results.map((face) => face.presence > 0)).toEqual(expected);
});

it('reuses threshold buffers without overwriting frames awaiting submission', async (ctx) => {
  requireFeature(ctx, root, 'shader-f16');
  const runner = await tracker();
  const source = rgbaTexture(root, frame(true, true), WIDTH, HEIGHT);
  const target = result(runner);
  const deferred = result(runner);
  // Warm up both paths and their caller-owned targets before counting.
  await runner.trackFace(source);
  runner.encodeTrackFace({ source, target, presenceThreshold: 0.6 });
  root.unwrap(deferred);
  const before = liveBuffers();
  const encoder = device.createCommandEncoder();
  runner.encodeTrackFace({ source, target: deferred, encoder, presenceThreshold: 0.99 });
  const pending = encoder.finish();
  for (let i = 0; i < 50; i++) {
    const options = { detectionThreshold: i / 100, presenceThreshold: (i + 1) / 100 };
    runner.encodeTrackFace({ source, target, ...options });
    expect(await runner.trackFace(source, options)).not.toBeNull();
  }
  device.queue.submit([pending]);
  expect(buffersSince(before)).toEqual([]);
  expect((await deferred.read()).presence).toBe(0);
  expect((await target.read()).presence).toBeGreaterThan(0.9);
});

it('rejects null and primitive options on both paths', async (ctx) => {
  requireFeature(ctx, root, 'shader-f16');
  const runner = await tracker();
  const source = rgbaTexture(root, frame(true, true), WIDTH, HEIGHT);
  for (const options of [null, 0, '']) {
    // @ts-expect-error JavaScript callers can supply a non-object.
    await expect(runner.trackFace(source, options)).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    });
    // @ts-expect-error The same applies to the GPU options.
    expect(() => runner.encodeTrackFace(options)).toThrowError(
      expect.objectContaining({ code: 'INVALID_ARGUMENT' }),
    );
  }
});

it('rejects invalid thresholds on both paths before advancing the crop', async (ctx) => {
  requireFeature(ctx, root, 'shader-f16');
  const runner = await tracker();
  const source = rgbaTexture(root, frame(true, true), WIDTH, HEIGHT);
  const target = result(runner);
  for (const options of [
    { detectionThreshold: NaN },
    { detectionThreshold: -0.1 },
    { presenceThreshold: 1.1 },
    { presenceThreshold: Infinity },
  ]) {
    await expect(runner.trackFace(source, options)).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
    });
    expect(() => runner.encodeTrackFace({ source, target, ...options })).toThrowError(
      expect.objectContaining({ code: 'INVALID_ARGUMENT' }),
    );
  }
  expect(await runner.trackFace(imageBuffer(frame(false, true), WIDTH, HEIGHT))).toBeNull();
});

it('records multiple frames without submitting, mapping, uploading or allocating intermediate buffers', async (ctx) => {
  requireFeature(ctx, root, 'shader-f16');
  const runner = await tracker();
  const a = rgbaTexture(root, frame(true, true), WIDTH, HEIGHT);
  const b = rgbaTexture(root, frame(false, true), WIDTH, HEIGHT);
  const blank = rgbaTexture(root, frame(false, false), WIDTH, HEIGHT);
  const one = result(runner),
    two = result(runner),
    missing = result(runner);
  // TypeGPU creates a buffer on first unwrap. Allocate the caller's targets before counting.
  for (const target of [one, two, missing]) root.unwrap(target);
  const face = two.as('readonly');
  const controls = root.createMutable(d.vec4f);
  onTestFinished(() => controls.buffer.destroy());
  const consumer = root.createComputePipeline({
    compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
      'use gpu';
      const nose = face.$.landmarks[1]!;
      controls.$ = d.vec4f(nose.x, nose.y, face.$.blendshapes[38]!, face.$.presence);
    }),
  });
  root.unwrap(controls.buffer);
  const encoder = device.createCommandEncoder();
  const submit = vi.spyOn(device.queue, 'submit');
  const map = vi.spyOn(GPUBuffer.prototype, 'mapAsync');
  const upload = vi.spyOn(device.queue, 'writeBuffer');
  const pixels = vi.spyOn(device.queue, 'writeTexture');
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    runner.encodeTrackFace({ source: a, target: one, encoder });
    const count = allocate.mock.calls.length;
    runner.encodeTrackFace({ source: b, target: root.unwrap(two), encoder });
    runner.encodeTrackFace({ source: blank, target: missing, encoder });
    const pass = encoder.beginComputePass();
    consumer.with(pass).dispatchWorkgroups(1);
    pass.end();
    expect(submit).not.toHaveBeenCalled();
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    expect(map).not.toHaveBeenCalled();
    expect(upload).not.toHaveBeenCalled();
    expect(pixels).not.toHaveBeenCalled();
    expect(allocate).toHaveBeenCalledTimes(count);
    expect(allocate.mock.calls.some(([desc]) => desc.usage & GPUBufferUsage.MAP_READ)).toBe(false);
  } finally {
    vi.restoreAllMocks();
  }
  expectClose(await controls.buffer.read(), [
    116,
    57,
    1 / (1 + Math.exp(-2)),
    1 / (1 + Math.exp(-4)),
  ]);
  expect((await one.read()).landmarks[1]).toEqual({ x: 116, y: 60, z: -3 });
  expect((await two.read()).landmarks[1]).toEqual({ x: 116, y: 57, z: -2.25 });
  const empty = await missing.read();
  expect(empty.presence).toBe(0);
  expect(empty.landmarks[1]).toEqual({ x: 0, y: 0, z: 0 });
  expect(empty.blendshapes[38]).toBe(0);
  runner.encodeTrackFace({ source: a, target: missing });
  runner.dispose();
  expect((await missing.read()).presence).toBeGreaterThan(0.9);
  expect(a.width).toBe(WIDTH);
});

it('checks buffers, rejects in-flight reads on dispose and releases runner resources', async (ctx) => {
  requireFeature(ctx, root, 'shader-f16');
  const source = rgbaTexture(root, frame(true, true), WIDTH, HEIGHT);
  const small = root.createBuffer(d.f32).$usage('storage');
  onTestFinished(() => small.destroy());
  const runner = await tracker();
  expect(() => runner.encodeTrackFace({ source, target: root.unwrap(small) })).toThrowError(
    expect.objectContaining({ code: 'INVALID_ARGUMENT' }),
  );
  const pending = runner.trackFace(source);
  runner.dispose();
  runner.dispose();
  await expect(pending).rejects.toMatchObject({ code: 'RESOURCE_DISPOSED' });
  await expect(runner.trackFace(source)).rejects.toMatchObject({ code: 'RESOURCE_DISPOSED' });
  expect(() => runner.encodeTrackFace({ source, target: root.unwrap(small) })).toThrowError(
    expect.objectContaining({ code: 'RESOURCE_DISPOSED' }),
  );
  const before = liveBuffers();
  const next = await tracker();
  await next.trackFace(source);
  await next.trackFace(source, { presenceThreshold: 0.7 });
  next.dispose();
  expect(buffersSince(before)).toEqual([]);
});

it('uses an external video texture and shares the crop between CPU and GPU calls', async (ctx) => {
  requireFeature(ctx, root, 'shader-f16');
  const runner = await tracker();
  const out = result(runner);
  const video = new VideoFrame(frame(true, true), {
    format: 'RGBA',
    codedWidth: WIDTH,
    codedHeight: HEIGHT,
    timestamp: 0,
  });
  try {
    const encoder = root['~unstable'].createCommandEncoder();
    runner.encodeTrackFace({
      source: device.importExternalTexture({ source: video }),
      target: out,
      encoder,
    });
    encoder.submit();
  } finally {
    video.close();
  }
  expect((await out.read()).landmarks[1]).toEqual({ x: 116, y: 60, z: -3 });
  const green = imageBuffer(frame(false, true), WIDTH, HEIGHT);
  expect((await runner.trackFace(green))?.landmarks[1]).toEqual({ x: 116, y: 57, z: -2.25 });
  // A size change invalidates the region even when the crop would score well.
  expect(await runner.trackFace(imageBuffer(frame(false, true), HEIGHT, WIDTH))).toBeNull();
});

it.for(['rgb', 'bgr', 'bgra', 'rgba'] as const)(
  'reads a %s frame at a nonzero byte offset',
  async (format, ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await tracker();
    const pixels = frame(true, true);
    const channels = format.length;
    const data = new Uint8Array(WIDTH * HEIGHT * channels + 7).subarray(7);
    for (let i = 0; i < WIDTH * HEIGHT; i++) {
      data[i * channels + format.indexOf('r')] = pixels[i * 4]!;
      data[i * channels + 1] = pixels[i * 4 + 1]!;
    }
    expect(
      (await runner.trackFace(imageBuffer(data, WIDTH, HEIGHT, format)))?.landmarks[1],
    ).toEqual({ x: 116, y: 60, z: -3 });
  },
);

it('reports non-object frames as invalid arguments on both paths', async (ctx) => {
  requireFeature(ctx, root, 'shader-f16');
  const runner = await tracker();
  const target = result(runner);
  for (const source of [null, undefined, 42]) {
    // @ts-expect-error JavaScript callers can pass a non-image.
    await expect(runner.trackFace(source)).rejects.toMatchObject({ code: 'INVALID_ARGUMENT' });
    // @ts-expect-error The same applies to the GPU source.
    expect(() => runner.encodeTrackFace({ source, target })).toThrowError(
      expect.objectContaining({ code: 'INVALID_ARGUMENT' }),
    );
  }
});

it('rejects incorrect usages without advancing the crop', async (ctx) => {
  requireFeature(ctx, root, 'shader-f16');
  const runner = await tracker();
  const bad = device.createBuffer({
    size: d.sizeOf(runner.schemas.output),
    usage: GPUBufferUsage.COPY_DST,
  });
  const texture = device.createTexture({
    size: [WIDTH, HEIGHT],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.COPY_DST,
  });
  onTestFinished(() => {
    bad.destroy();
    texture.destroy();
  });
  const input = rgbaTexture(root, frame(true, true), WIDTH, HEIGHT);
  const target = result(runner);
  for (const options of [
    { source: input, target: bad },
    { source: texture, target },
  ]) {
    expect(() => runner.encodeTrackFace(options)).toThrowError(
      expect.objectContaining({ code: 'INVALID_ARGUMENT' }),
    );
  }
  expect(await runner.trackFace(imageBuffer(frame(false, true), WIDTH, HEIGHT))).toBeNull();
});
