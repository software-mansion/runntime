/** createHandTracker on weights that are zero but for the biases of the
 *  heads, so both networks give the same known outputs for any frame and
 *  the hand the runner returns follows from arithmetic. */
import { describe, expect, it, onTestFinished } from 'vitest';
import { nn } from '../../../../src/core/index.ts';
import { HandsModel } from '../../../../src/zoo/hands/model.ts';
import { HAND_LANDMARKS, PALM_VALUES } from '../../../../src/zoo/hands/pipeline.ts';
import { createHandTracker } from '../../../../src/zoo/tasks/cv/handTracking.ts';
import { expectClose, gpu, requireFeature } from '../../../gpu.ts';
import { tensorsFile } from '../../randomWeights.ts';
import { randomRgba, rgbaTexture } from './images.ts';

const { root } = await gpu();

/** The frame is twice the palm detector's 192 pixel input across, so one
 *  pixel of that input is 2 of the frame, and the input's middle row is the
 *  frame's. */
const WIDTH = 384;
const HEIGHT = 192;

/** What every anchor says, in pixels of the palm detector's input: a box on
 *  the anchor, PALM_SIZE wide and high, the wrist PALM_REACH under its
 *  centre and the middle finger as far over it. Boxes this large all
 *  overlap, so they merge into one palm on the mean of the anchors, the
 *  middle of the input. */
const PALM_SIZE = 4000;
const PALM_REACH = 40;
const PALM_BOX = [0, 0, PALM_SIZE, PALM_SIZE, 0, PALM_REACH, 0, 0, 0, -PALM_REACH];
/** sigmoid(10) > 0.9999. */
const PALM_SCORE = 10;

/** The landmark network's outputs. Landmarks are pixels of its 224 pixel
 *  crop; every value is one f16 holds exactly. */
const LANDMARKS = HAND_LANDMARKS.flatMap((_, i) => [56 + 5 * i, 200 - 7 * i, i - 10]);
const WORLD_LANDMARKS = LANDMARKS.map((_, i) => (i - 31) / 512);
const PRESENCE = 4;
const HANDEDNESS = -1;

/** The landmark network's four heads, its only Linear layers. */
const LINEAR_WEIGHT = /^landmarks\.(landmarks|world_landmarks|presence|handedness)\.weight$/;

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** The square the landmark network reads after the palm is found: the palm
 *  box times 2.6, moved half the box towards the fingers, which point up. */
const REGION = {
  xCenter: WIDTH / 2,
  yCenter: HEIGHT / 2 - (2 * PALM_SIZE) / 2,
  size: 2 * PALM_SIZE * 2.6,
};

async function handTracker(maxHands?: number) {
  const template = new HandsModel({ root });
  const biases: Record<string, (i: number) => number> = {
    'palm.heads.0.score.bias': () => PALM_SCORE,
    'palm.heads.1.score.bias': () => PALM_SCORE,
    'palm.heads.0.box.bias': (i) => PALM_BOX[i % PALM_VALUES] ?? 0,
    'palm.heads.1.box.bias': (i) => PALM_BOX[i % PALM_VALUES] ?? 0,
    'landmarks.landmarks.bias': (i) => LANDMARKS[i]!,
    'landmarks.world_landmarks.bias': (i) => WORLD_LANDMARKS[i]!,
    'landmarks.presence.bias': () => PRESENCE,
    'landmarks.handedness.bias': () => HANDEDNESS,
  };
  // A checkpoint holds a conv weight as [out, in / groups, k, k]. A stride 2
  // conv of these networks runs one tap larger than its checkpoint's.
  const convShapes = new Map<string, number[]>();
  for (const [name, layer] of template.namedModules()) {
    if (!(layer instanceof nn.Conv2d)) continue;
    const { kernelSize, stride = 1, groups = 1 } = layer.opts;
    // Every kernel of these networks is square.
    const size = typeof kernelSize === 'number' ? kernelSize : kernelSize[0];
    const taps = stride === 2 ? size - 1 : size;
    convShapes.set(`${name}.weight`, [layer.outChannels, layer.inChannels / groups, taps, taps]);
  }
  const tensors = [...template.namedParameters()].map(([name, p]) => {
    const dims = [...(p.shape.dims ?? [p.shape.elems])];
    // A Linear weight is [out, in] there; the model keeps it [in, out].
    const shape = convShapes.get(name) ?? (LINEAR_WEIGHT.test(name) ? dims.reverse() : dims);
    const elems = shape.reduce((a, b) => a * b, 1);
    return {
      name,
      shape,
      data: Float32Array.from({ length: elems }, (_, i) => biases[name]?.(i) ?? 0),
    };
  });
  template.dispose();
  expect(tensors.map(({ name }) => name)).toEqual(expect.arrayContaining(Object.keys(biases)));
  const runner = await createHandTracker({ modelPath: tensorsFile(tensors), maxHands });
  onTestFinished(() => runner.dispose());
  return runner;
}

const frame = (seed: number) => rgbaTexture(root, randomRgba(WIDTH, HEIGHT, seed), WIDTH, HEIGHT);

describe('createHandTracker', () => {
  it('finds a hand on one frame and reads its landmarks from the next', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker();
    expect(await runner.trackHands(frame(1))).toEqual([]);

    const hands = await runner.trackHands(frame(2));
    expect(hands.length).toBe(1);
    const [hand] = hands;
    expectClose([hand!.presence, hand!.handedness], [sigmoid(PRESENCE), sigmoid(HANDEDNESS)], {
      atol: 2e-3,
    });
    // A point of the crop, 0 to 1 across it, is that share of the square.
    const perPixel = REGION.size / 224;
    expectClose(
      runner.landmarkNames.flatMap((name) => {
        const { x, y, z } = hand!.landmarks[name];
        return [x, y, z];
      }),
      HAND_LANDMARKS.flatMap((_, i) => [
        REGION.xCenter + (LANDMARKS[3 * i]! - 112) * perPixel,
        REGION.yCenter + (LANDMARKS[3 * i + 1]! - 112) * perPixel,
        LANDMARKS[3 * i + 2]! * perPixel,
      ]),
      { atol: 0.5, rtol: 1e-4 },
    );
    expectClose(
      runner.landmarkNames.flatMap((name) => {
        const { x, y, z } = hand!.worldLandmarks[name];
        return [x, y, z];
      }),
      WORLD_LANDMARKS,
      { atol: 1e-6 },
    );
  });

  it('keeps following the hand on later frames', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker(1);
    await runner.trackHands(frame(1));
    for (const seed of [2, 3, 4]) {
      expect((await runner.trackHands(frame(seed))).length).toBe(1);
    }
  });

  it('drops a hand whose presence is under the threshold', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker();
    await runner.trackHands(frame(1));
    // sigmoid(4) is 0.982
    expect(await runner.trackHands(frame(2), { presenceThreshold: 0.99 })).toEqual([]);
  });

  it('finds no palm scored under the threshold', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker();
    // sigmoid(10) is 0.99995
    await runner.trackHands(frame(1), { palmThreshold: 0.99999 });
    expect(await runner.trackHands(frame(2))).toEqual([]);
  });

  it('starts over after reset()', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker();
    await runner.trackHands(frame(1));
    runner.reset();
    expect(await runner.trackHands(frame(2))).toEqual([]);
    expect((await runner.trackHands(frame(3))).length).toBe(1);
  });

  it('takes a TypeGPU texture as the frame', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker();
    const texture = root.createTexture({ size: [WIDTH, HEIGHT], format: 'rgba8unorm' });
    onTestFinished(() => texture.destroy());
    const sampled = texture.$usage('sampled');
    await runner.trackHands(sampled);
    expect((await runner.trackHands(sampled)).length).toBe(1);
  });

  it.each([
    { name: 'an sRGB texture', format: 'rgba8unorm-srgb', usage: GPUTextureUsage.TEXTURE_BINDING },
    {
      name: 'a texture without TEXTURE_BINDING',
      format: 'rgba8unorm',
      usage: GPUTextureUsage.COPY_DST,
    },
  ] as const)('refuses $name as the frame', async ({ format, usage }) => {
    const runner = await handTracker();
    const texture = root.device.createTexture({ size: [WIDTH, HEIGHT], format, usage });
    onTestFinished(() => texture.destroy());
    expect(() => runner.trackHands(texture)).toThrow(
      expect.objectContaining({ code: 'INVALID_ARGUMENT' }),
    );
  });

  it.each([0, 1.5, -1])('refuses maxHands %s', async (maxHands) => {
    await expect(handTracker(maxHands)).rejects.toThrow(/maxHands/);
  });

  it('refuses a frame after dispose()', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker();
    runner.dispose();
    expect(() => runner.trackHands(frame(1))).toThrow(/disposed/);
  });
});
