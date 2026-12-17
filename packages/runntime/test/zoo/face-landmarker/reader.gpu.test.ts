/** createFaceLandmarksReader on weights that are zero but for the biases of
 *  the heads, so the network gives the same known outputs for any frame.
 *  The cases under 'on the pixels of the frame' add a few weights, so the
 *  first four landmark values say how green each quarter of a crop is. */
import { describe, expect, it, onTestFinished } from 'vitest';
import { nn, type ImageRegion } from '../../../src/core/internal.ts';
import { FaceLandmarksModel } from '../../../src/zoo/face-landmarker/model.ts';
import { FACE_LANDMARK_COUNT } from '../../../src/zoo/face-landmarker/pipeline.ts';
import { createFaceLandmarksReader } from '../../../src/zoo/face-landmarker/reader.ts';
import { openWeights } from '../../../src/zoo/load.ts';
import { expectClose, gpu, requireFeature } from '../../gpu.ts';
import { randomRgba, rgbaTexture } from '../tasks/cv/images.ts';
import { tensorsFile } from '../randomWeights.ts';

const { root } = await gpu();

const WIDTH = 512;
const HEIGHT = 256;

/** The landmark head's outputs, pixels of the 256 pixel crop: every value
 *  is one f16 holds exactly. */
const LANDMARKS = Array.from({ length: 3 * FACE_LANDMARK_COUNT }, (_, i) => (i % 256) - 64);
/** The presence head's output, before the sigmoid. */
const PRESENCE = 2;

/** What a landmark value gains for a quarter of the crop that holds green. */
const GREEN_GAIN = 64;

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

interface ReaderOptions {
  maxFaces?: number;
  /** Makes the first four landmark values GREEN_GAIN times the most green
   *  in the crop's top left, top right, bottom left and bottom right
   *  quarter. */
  seesPixels?: boolean;
  /** False loads without the run of the network. */
  warmUp?: boolean;
}

async function reader({ maxFaces = 2, seesPixels = false, warmUp }: ReaderOptions = {}) {
  const template = new FaceLandmarksModel({ root });
  const values: Record<string, (i: number) => number> = {
    'landmarks.bias': (i) => (seesPixels && i < 4 ? 0 : LANDMARKS[i]!),
    'presence.bias': () => PRESENCE,
  };
  if (seesPixels) {
    // The first conv writes the green of the input pixel under its middle
    // tap to channel 0: of its 3 · 9 weights for that channel, the one of
    // input channel 1 and tap 4. Every block adds its input to its output,
    // max-pooled where the block halves the map, so with weights of zero
    // channel 0 reaches the 2 × 2 map as the most green in each quarter of
    // the crop. Landmark value q reads channel 0 under tap q of its 2 × 2
    // kernel, the first 4 of its 128 · 4 weights.
    values['stem.conv.weight'] = (i) => (i === 9 + 4 ? 1 : 0);
    values['landmarks.weight'] = (i) =>
      i < 4 * 512 && i % 512 === Math.floor(i / 512) ? GREEN_GAIN : 0;
  }
  const tensors = [...template.namedParameters()].map(([name, p]) => {
    const layer = [...template.namedModules()].find(([module]) => `${module}.weight` === name)?.[1];
    let shape = [...(p.shape.dims ?? [p.shape.elems])];
    if (layer instanceof nn.Conv2d) {
      // A checkpoint holds a conv weight as [out, in / groups, k, k], and
      // every kernel of this network is square.
      const { kernelSize, groups = 1 } = layer.opts;
      const taps = typeof kernelSize === 'number' ? kernelSize : kernelSize[0];
      shape = [layer.outChannels, layer.inChannels / groups, taps, taps];
    }
    const elems = shape.reduce((a, b) => a * b, 1);
    return {
      name,
      shape,
      data: Float32Array.from({ length: elems }, (_, i) => values[name]?.(i) ?? 0),
    };
  });
  template.dispose();
  expect(tensors.map(({ name }) => name)).toEqual(expect.arrayContaining(Object.keys(values)));
  const made = await createFaceLandmarksReader(await openWeights(tensorsFile(tensors)), {
    maxFaces,
    warmUp,
  });
  onTestFinished(() => made.dispose());
  return made;
}

const frame = (seed: number) => rgbaTexture(root, randomRgba(WIDTH, HEIGHT, seed), WIDTH, HEIGHT);

/** A frame that is green left of its middle column and black right of it. */
function halfGreen(): GPUTexture {
  const bytes = new Uint8Array(WIDTH * HEIGHT * 4);
  for (let pixel = 0; pixel < WIDTH * HEIGHT; pixel++) {
    bytes.set([0, pixel % WIDTH < WIDTH / 2 ? 255 : 0, 0, 255], pixel * 4);
  }
  return rgbaTexture(root, bytes, WIDTH, HEIGHT);
}

/** A square of 256 pixels, one frame pixel per pixel of the crop. */
const region = (xCenter: number, yCenter: number, rotation = 0): ImageRegion => ({
  xCenter,
  yCenter,
  size: 256,
  rotation,
});

/** The landmark values of a crop whose quarters hold the given greens. */
const greens = (...quarters: number[]) => quarters.map((green) => (green * GREEN_GAIN) / 256);

describe('createFaceLandmarksReader', () => {
  it('gives the landmarks over the side of the crop, and the presence after its sigmoid', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const faces = await (await reader()).read(frame(1), [region(100, 100, 0.3)]);
    expect(faces.length).toBe(1);
    expectClose(
      faces[0]!.landmarks,
      LANDMARKS.map((value) => value / 256),
      { atol: 1e-6, rtol: 0 },
    );
    expectClose([faces[0]!.presence], [sigmoid(PRESENCE)], { atol: 1e-6, rtol: 0 });
  });

  it('gives one reading per region, up to maxFaces, and none without a region', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const made = await reader({ maxFaces: 2 });
    const regions = [region(100, 100), region(200, 100), region(300, 100)];
    expect(await made.read(frame(1), [])).toEqual([]);
    expect((await made.read(frame(1), regions.slice(0, 1))).length).toBe(1);
    expect((await made.read(frame(1), regions)).length).toBe(2);
  });

  it('loads without the warm-up run', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const made = await reader({ warmUp: false });
    const [face] = await made.read(frame(1), [region(100, 100)]);
    expectClose([face!.presence], [sigmoid(PRESENCE)], { atol: 1e-6, rtol: 0 });
  });

  it('rejects a call in flight when dispose() runs', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const made = await reader();
    const inFlight = made.read(frame(1), [region(100, 100)]);
    made.dispose();
    await expect(inFlight).rejects.toThrow();
  });

  describe('on the pixels of the frame', () => {
    // The square sits on the frame's middle, so the green half of the frame
    // is the half of the crop that the square's turn puts on the left.
    it.for([
      { name: 'upright', rotation: 0, want: greens(1, 0, 1, 0) },
      // The crop's rows run down the frame, and its top is the frame's right.
      { name: 'a quarter clockwise', rotation: Math.PI / 2, want: greens(0, 0, 1, 1) },
      { name: 'half a turn', rotation: Math.PI, want: greens(0, 1, 0, 1) },
      { name: 'a quarter anticlockwise', rotation: -Math.PI / 2, want: greens(1, 1, 0, 0) },
    ])('crops a square turned $name', async ({ rotation, want }, ctx) => {
      requireFeature(ctx, root, 'shader-f16');
      const made = await reader({ seesPixels: true });
      const [face] = await made.read(halfGreen(), [region(WIDTH / 2, HEIGHT / 2, rotation)]);
      expectClose(face!.landmarks.subarray(0, 4), want, { atol: 1e-6, rtol: 0 });
    });

    it.for([
      { name: 'left of the frame', xCenter: -300, want: greens(1, 1, 1, 1) },
      { name: 'right of the frame', xCenter: WIDTH + 300, want: greens(0, 0, 0, 0) },
    ])("repeats the frame's edge in a square $name", async ({ xCenter, want }, ctx) => {
      requireFeature(ctx, root, 'shader-f16');
      const made = await reader({ seesPixels: true });
      const [face] = await made.read(halfGreen(), [region(xCenter, HEIGHT / 2)]);
      expectClose(face!.landmarks.subarray(0, 4), want, { atol: 1e-6, rtol: 0 });
    });

    it('reads every region of a call from its own crop, in their order', async (ctx) => {
      requireFeature(ctx, root, 'shader-f16');
      const made = await reader({ seesPixels: true, maxFaces: 3 });
      const faces = await made.read(halfGreen(), [
        region(128, HEIGHT / 2),
        region(384, HEIGHT / 2),
        region(WIDTH / 2, HEIGHT / 2),
      ]);
      expect(faces.map((face) => [...face.landmarks.subarray(0, 4)])).toEqual([
        greens(1, 1, 1, 1),
        greens(0, 0, 0, 0),
        greens(1, 0, 1, 0),
      ]);
      // The values past the first four are the bias, whatever the crop.
      for (const face of faces) {
        expectClose(
          face.landmarks.subarray(4),
          LANDMARKS.slice(4).map((value) => value / 256),
          { atol: 1e-6, rtol: 0 },
        );
      }
    });

    it('gives each of two calls in flight its own reading', async (ctx) => {
      requireFeature(ctx, root, 'shader-f16');
      const made = await reader({ seesPixels: true });
      const image = halfGreen();
      const [left, right] = await Promise.all([
        made.read(image, [region(128, HEIGHT / 2)]),
        made.read(image, [region(384, HEIGHT / 2)]),
      ]);
      expect([...left![0]!.landmarks.subarray(0, 4)]).toEqual(greens(1, 1, 1, 1));
      expect([...right![0]!.landmarks.subarray(0, 4)]).toEqual(greens(0, 0, 0, 0));
    });
  });
});
