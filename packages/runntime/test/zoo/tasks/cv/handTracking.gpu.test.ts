/** createHandTracker on weights that are zero but for the biases of the
 *  heads, so both networks give the same known outputs for any frame and
 *  the hand the runner returns follows from arithmetic. The cases under
 *  'on the pixels of the frame' add a few weights of 1, so a palm is found
 *  where the frame is red and handedness says how green the hand's crop is. */
import { describe, expect, it, onTestFinished, vi } from 'vitest';
import { nn } from '../../../../src/core/index.ts';
import { IDLE_READBACKS } from '../../../../src/zoo/hands/detector.ts';
import { HandsModel } from '../../../../src/zoo/hands/model.ts';
import { HAND_LANDMARKS, PALM_VALUES } from '../../../../src/zoo/hands/pipeline.ts';
import { createHandTracker, type Hand } from '../../../../src/zoo/tasks/cv/handTracking.ts';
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

/** Landmarks of a hand with its fingers up, in pixels of the crop: the
 *  wrist at the bottom of a box from `left` to `right` and from 80 to 160,
 *  the bases of the index, middle and ring fingers along its top, the rest
 *  in its middle. The square to read next is twice the box's width, on the
 *  box's middle column and on 120 − 0.1 · 80 = 112, the crop's middle row. */
const uprightHand = (left: number, right: number) =>
  HAND_LANDMARKS.flatMap((_, i) => {
    const middle = (left + right) / 2;
    const corners: Record<number, [number, number]> = {
      0: [middle, 160],
      5: [left, 80],
      9: [middle, 80],
      13: [right, 80],
    };
    return [...(corners[i] ?? [middle, 120]), i - 10];
  });

/** Landmarks of a hand with its fingers to the crop's right: the wrist at
 *  (72, 112), the bases of the index, middle and ring fingers on column
 *  152, on rows 56, 112 and 168, the rest in the crop's middle. Turned
 *  upright the hand's box is 112 wide and 80 high, around the crop's
 *  middle. The square to read next is 224 pixels of the crop, turned a
 *  quarter clockwise, its middle 0.1 · 80 = 8 right of the crop's. */
const SIDEWAYS_HAND = HAND_LANDMARKS.flatMap((_, i) => {
  const corners: Record<number, [number, number]> = {
    0: [72, 112],
    5: [152, 56],
    9: [152, 112],
    13: [152, 168],
  };
  return [...(corners[i] ?? [112, 112]), i - 10];
});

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

/** With `PALM_SIZE` every anchor holds the same palm. With a smaller box a
 *  palm sits only where the frame is red: see SEES_PIXELS. */
interface TrackerOptions {
  maxHands?: number;
  landmarks?: number[];
  /** Width and height of every palm's box, in pixels of the palm
   *  detector's input. Under PALM_SIZE the networks read the frame. */
  palmSize?: number;
  /** A tensor to fill with NaN. */
  notANumber?: string;
  /** False loads without the run of each network. */
  warmUp?: boolean;
}

/** Twice PALM_SCORE: a cell with red 1 scores PALM_SCORE, one with red 0
 *  scores −PALM_SCORE, a sigmoid under 0.0001. */
const PALM_GAIN = 2 * PALM_SCORE;
/** Handedness is sigmoid(HANDEDNESS + HANDEDNESS_GAIN · green). */
const HANDEDNESS_GAIN = 2;

/** The landmark network's blocks that change the size or the channels of
 *  their map. The others add their input to their output, so with weights
 *  of zero they pass it on. */
const HAND_BLOCKS_WITHOUT_SKIP = [0, 1, 3, 5, 8, 11];

/** The convs that pass channel 0 of their input to channel 0 of their
 *  output, through the middle tap, when that weight is 1: the landmark
 *  network from its first conv to the map its heads average. */
const PASSES_CHANNEL_0 = new Set([
  'landmarks.stem.conv.weight',
  // Block 0 does not widen: it has no expand conv.
  'landmarks.blocks.0.depthwise.weight',
  'landmarks.blocks.0.project.weight',
  ...HAND_BLOCKS_WITHOUT_SKIP.slice(1).flatMap((block) =>
    ['expand', 'depthwise', 'project'].map((conv) => `landmarks.blocks.${block}.${conv}.weight`),
  ),
  'landmarks.tail.expand.weight',
  'landmarks.tail.depthwise.weight',
]);

async function handTracker({
  maxHands,
  landmarks = LANDMARKS,
  palmSize = PALM_SIZE,
  notANumber,
  warmUp,
}: TrackerOptions = {}) {
  const template = new HandsModel({ root });
  const seesPixels = palmSize !== PALM_SIZE;
  const palmBox = PALM_BOX.map((value) => (value === PALM_SIZE ? palmSize : value));
  const values: Record<string, (i: number) => number> = {
    'palm.heads.0.score.bias': () => (seesPixels ? -PALM_SCORE : PALM_SCORE),
    'palm.heads.1.score.bias': () => (seesPixels ? -PALM_SCORE : PALM_SCORE),
    'palm.heads.0.box.bias': (i) => palmBox[i % PALM_VALUES] ?? 0,
    'palm.heads.1.box.bias': (i) => palmBox[i % PALM_VALUES] ?? 0,
    'landmarks.landmarks.bias': (i) => landmarks[i]!,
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
  if (seesPixels) {
    // The palm detector. Its first conv writes the red of the input pixel
    // under its middle tap to channel 0. Every block adds its input to its
    // output, so with weights of zero channel 0 reaches the 12 × 12 map as
    // the most red in each cell of 16 input pixels, and the six anchors of
    // a cell score −PALM_SCORE + PALM_GAIN · red.
    values['palm.stem.conv.weight'] = (i) => (i === (5 * 5 - 1) / 2 ? 1 : 0);
    values['palm.heads.1.score.weight'] = (i) => (i % 256 === 0 ? PALM_GAIN : 0);
    // The landmark network. Its first conv takes green, the second input
    // channel, and the convs of PASSES_CHANNEL_0 hand it on, so the heads
    // read in feature 0 the mean green of 7 × 7 pixels of the crop.
    for (const name of PASSES_CHANNEL_0) {
      const [, , taps] = convShapes.get(name)!;
      const middle = (taps! * taps! - 1) / 2;
      const at = name === 'landmarks.stem.conv.weight' ? taps! * taps! + middle : middle;
      values[name] = (i) => (i === at ? 1 : 0);
    }
    values['landmarks.handedness.weight'] = (i) => (i === 0 ? HANDEDNESS_GAIN : 0);
  }
  if (notANumber !== undefined) values[notANumber] = () => NaN;
  const tensors = [...template.namedParameters()].map(([name, p]) => {
    const dims = [...(p.shape.dims ?? [p.shape.elems])];
    // A Linear weight is [out, in] there; the model keeps it [in, out].
    const shape = convShapes.get(name) ?? (LINEAR_WEIGHT.test(name) ? dims.reverse() : dims);
    const elems = shape.reduce((a, b) => a * b, 1);
    return {
      name,
      shape,
      data: Float32Array.from({ length: elems }, (_, i) => values[name]?.(i) ?? 0),
    };
  });
  template.dispose();
  expect(tensors.map(({ name }) => name)).toEqual(expect.arrayContaining(Object.keys(values)));
  const runner = await createHandTracker({ modelPath: tensorsFile(tensors), maxHands }, { warmUp });
  onTestFinished(() => runner.dispose());
  return runner;
}

const frame = (seed: number) => rgbaTexture(root, randomRgba(WIDTH, HEIGHT, seed), WIDTH, HEIGHT);

/** Side of a palm's mark in a painted frame: one cell of the palm
 *  detector's 12 × 12 map, 16 input pixels, is 32 frame pixels. */
const MARK = 32;

/** The frame pixel of the top left corner of a palm's mark, both multiples
 *  of MARK. */
type Mark = readonly [number, number];

/** RGBA bytes of a frame that is green left of its middle column and black
 *  right of it, with a red square of MARK at each of `marks`. A palm is
 *  found on each square's middle. */
function paintedBytes(marks: readonly Mark[]): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(WIDTH * HEIGHT * 4);
  for (let y = 0; y < HEIGHT; y++) {
    for (let x = 0; x < WIDTH; x++) {
      const marked = marks.some(
        ([left, top]) => x >= left && x < left + MARK && y >= top && y < top + MARK,
      );
      bytes.set([marked ? 255 : 0, x < WIDTH / 2 ? 255 : 0, 0, 255], (y * WIDTH + x) * 4);
    }
  }
  return bytes;
}

const painted = (marks: readonly Mark[]) => rgbaTexture(root, paintedBytes(marks), WIDTH, HEIGHT);

/** A painted frame as a camera gives it. Its external texture is gone once
 *  the frame is closed. */
function paintedVideoFrame(marks: readonly Mark[]): VideoFrame {
  const canvas = new OffscreenCanvas(WIDTH, HEIGHT);
  const pixels = new ImageData(new Uint8ClampedArray(paintedBytes(marks)), WIDTH, HEIGHT);
  canvas.getContext('2d')!.putImageData(pixels, 0, 0);
  return new VideoFrame(canvas, { timestamp: 0 });
}

/** The messages of the GPU errors no error scope caught, from now to the
 *  end of the test. Await the queue's submitted work before reading it. */
function uncapturedGpuErrors(): string[] {
  const messages: string[] = [];
  const listen = (event: GPUUncapturedErrorEvent) => messages.push(event.error.message);
  root.device.addEventListener('uncapturederror', listen);
  onTestFinished(() => root.device.removeEventListener('uncapturederror', listen));
  return messages;
}

/** The box of a palm found in a painted frame, in input pixels: 32 frame
 *  pixels. The square of its hand is 2.6 times that, 83.2 frame pixels,
 *  with its middle 16 above the mark's. */
const MARK_PALM_SIZE = 16;
const MARK_REGION_SIZE = 2 * MARK_PALM_SIZE * 2.6;

/** A hand whose next square is the square it was read from: a box 112 wide
 *  around the crop's middle column. */
const HAND_THAT_STAYS = uprightHand(56, 168);

/** Marks whose hands' squares lie whole in the green half and whole in the
 *  black half. */
const LEFT_MARK = [64, 64] as const;
const RIGHT_MARK = [288, 64] as const;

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
    // MediaPipe's z is the model's over 224 and over 0.4 (normalize_z), times
    // the square's width.
    const perPixel = REGION.size / 224;
    expectClose(
      runner.landmarkNames.flatMap((name) => {
        const { x, y, z } = hand!.landmarks[name];
        return [x, y, z];
      }),
      HAND_LANDMARKS.flatMap((_, i) => [
        REGION.xCenter + (LANDMARKS[3 * i]! - 112) * perPixel,
        REGION.yCenter + (LANDMARKS[3 * i + 1]! - 112) * perPixel,
        (LANDMARKS[3 * i + 2]! / 0.4) * perPixel,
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
    const runner = await handTracker({ maxHands: 1 });
    await runner.trackHands(frame(1));
    for (const seed of [2, 3, 4]) {
      expect((await runner.trackHands(frame(seed))).length).toBe(1);
    }
  });

  it('turns the crop, the landmarks and the world landmarks with the hand', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker({ maxHands: 1, landmarks: SIDEWAYS_HAND });
    await runner.trackHands(frame(1));
    // Read from the upright square of the palm, which gives the turned one.
    await runner.trackHands(frame(2));
    const [hand] = await runner.trackHands(frame(3));
    const perPixel = REGION.size / 224;
    // In a square turned a quarter clockwise the crop's x axis runs down
    // the frame and its y axis to the frame's left.
    expectClose(
      runner.landmarkNames.flatMap((name) => {
        const { x, y } = hand!.landmarks[name];
        return [x, y];
      }),
      HAND_LANDMARKS.flatMap((_, i) => [
        REGION.xCenter + 8 * perPixel - (SIDEWAYS_HAND[3 * i + 1]! - 112) * perPixel,
        REGION.yCenter + (SIDEWAYS_HAND[3 * i]! - 112) * perPixel,
      ]),
      { atol: 0.5, rtol: 1e-4 },
    );
    // MediaPipe turns a world landmark's x and y by the square's rotation:
    // (x cos − y sin, x sin + y cos), here (−y, x).
    expectClose(
      runner.landmarkNames.flatMap((name) => {
        const { x, y, z } = hand!.worldLandmarks[name];
        return [x, y, z];
      }),
      HAND_LANDMARKS.flatMap((_, i) => [
        -WORLD_LANDMARKS[3 * i + 1]!,
        WORLD_LANDMARKS[3 * i]!,
        WORLD_LANDMARKS[3 * i + 2]!,
      ]),
      { atol: 1e-6 },
    );
  });

  it('reads each of two calls in flight from its own square', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    // A hand whose box is 10 pixels of the crop right of its middle: every
    // read moves the square 10 to the right, at the same size.
    const runner = await handTracker({ maxHands: 1, landmarks: uprightHand(66, 178) });
    const perPixel = REGION.size / 224;
    await runner.trackHands(frame(1));
    await runner.trackHands(frame(2));
    // The square is now one step right of the palm's. `second` is made
    // while `first` is in flight and reads the same square. `third` is made
    // when `first` is done, which moved the square a step, and while
    // `second` is in flight.
    const first = runner.trackHands(frame(3));
    const second = runner.trackHands(frame(4));
    let third: Promise<Hand[]> | undefined;
    await first.then(() => {
      third = runner.trackHands(frame(5));
    });
    const steps = await Promise.all([first, second, third!]);
    // The wrist is on the box's middle column, 10 right of the square's.
    expectClose(
      steps.map(([hand]) => hand!.landmarks.wrist.x),
      [1, 1, 2].map((step) => REGION.xCenter + (step * 10 + 10) * perPixel),
      { atol: 0.5, rtol: 1e-4 },
    );
  });

  it('starts a second hand only on a palm away from the one it follows', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    // A box 112 wide around column 154: the next square has the size of the
    // crop, 224, and sits 154 − 112 = 42 to the right, 3/16 of its side. The
    // palm stays where it is, so the followed square moves off it by 3/16
    // of a side per frame.
    const runner = await handTracker({ landmarks: uprightHand(98, 210) });
    const counts: number[] = [];
    for (const seed of [1, 2, 3, 4]) counts.push((await runner.trackHands(frame(seed))).length);
    // After the second frame the squares are 3/16 apart and overlap by
    // (1 − 3/16) / (1 + 3/16) = 0.68: one hand. After the third they are
    // 6/16 apart and overlap by 0.45, so the palm starts a second hand, and
    // the fourth frame reads both. Their landmarks are 6/16 of a side apart,
    // the palm is under half a side: two hands, not one twice.
    expect(counts).toEqual([0, 1, 1, 2]);
  });

  it('returns a hand two squares hold once, and follows it once', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    // A box 168 wide around the crop's middle column: the next square is
    // 336, 1.5 times the crop, on the same centre. The palm's square
    // overlaps it by 1 / 1.5² = 0.44, so the palm starts a second hand.
    const runner = await handTracker({ landmarks: uprightHand(28, 196) });
    const counts: number[] = [];
    for (const seed of [1, 2, 3, 4]) counts.push((await runner.trackHands(frame(seed))).length);
    // The third frame reads both squares. The 17 landmarks on (112, 120)
    // land 8 / 224 · 0.5 = 0.02 of the palm's square apart, and near is 0.2
    // of the larger palm, wrist (112, 160) to index (28, 80): 116 / 224 · 1.5
    // · 0.2 = 0.16. The boxes around the landmarks overlap by 0.44. One hand,
    // and the fourth frame follows one.
    expect(counts).toEqual([0, 1, 1, 1]);
  });

  it('drops a hand whose presence is under the threshold', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker();
    await runner.trackHands(frame(1));
    // sigmoid(4) is 0.982
    expect(await runner.trackHands(frame(2), { presenceThreshold: 0.99 })).toEqual([]);
  });

  // MediaPipe keeps a hand whose presence is over the threshold.
  it('drops a hand whose presence is the threshold', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker({ maxHands: 1 });
    await runner.trackHands(frame(1));
    const [hand] = await runner.trackHands(frame(2));
    const hands = await runner.trackHands(frame(3), { presenceThreshold: hand!.presence });
    expect(hands).toEqual([]);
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

  describe('on the pixels of the frame', () => {
    const tracker = () => handTracker({ palmSize: MARK_PALM_SIZE, landmarks: HAND_THAT_STAYS });
    const wrists = (hands: readonly Hand[]) => hands.map(({ landmarks }) => landmarks.wrist);

    it('reads each hand from its own square', async (ctx) => {
      requireFeature(ctx, root, 'shader-f16');
      const runner = await tracker();
      const picture = painted([LEFT_MARK, RIGHT_MARK]);
      expect(await runner.trackHands(picture)).toEqual([]);
      const hands = await runner.trackHands(picture);
      // The wrist is on the crop's middle column, 48 of 224 under its
      // middle row, which is 16 above the middle of the mark.
      const wristY = 64 + MARK / 2 - 16 + (48 / 224) * MARK_REGION_SIZE;
      expectClose(
        wrists(hands).flatMap(({ x, y }) => [x, y]),
        [64 + MARK / 2, wristY, 288 + MARK / 2, wristY],
        { atol: 0.05 },
      );
      // The left square is all green, the right one all black.
      expectClose(
        hands.map(({ handedness }) => handedness),
        [sigmoid(HANDEDNESS + HANDEDNESS_GAIN), sigmoid(HANDEDNESS)],
        { atol: 2e-3 },
      );
    });

    it("reads the frame's edge where a hand's square leaves the frame", async (ctx) => {
      requireFeature(ctx, root, 'shader-f16');
      const runner = await tracker();
      // The square of this hand is around (16, 0): three quarters of it lie
      // outside the frame, next to its green half.
      const picture = painted([[0, 0]]);
      await runner.trackHands(picture);
      const [hand] = await runner.trackHands(picture);
      expectClose([hand!.handedness], [sigmoid(HANDEDNESS + HANDEDNESS_GAIN)], { atol: 2e-3 });
    });

    /** The wrist of a hand found on LEFT_MARK: on the crop's middle column,
     *  48 of 224 under its middle row, which is 16 above the mark's middle. */
    const LEFT_WRIST = [64 + MARK / 2, 64 + MARK / 2 - 16 + (48 / 224) * MARK_REGION_SIZE];

    it('reads video frames that are closed as soon as the call returns', async (ctx) => {
      requireFeature(ctx, root, 'shader-f16');
      const runner = await tracker();
      const errors = uncapturedGpuErrors();
      const track = () => {
        const videoFrame = paintedVideoFrame([LEFT_MARK]);
        const hands = runner.trackHands(root.device.importExternalTexture({ source: videoFrame }));
        videoFrame.close();
        return hands;
      };
      expect(await track()).toEqual([]);
      expectClose(
        wrists(await track()).flatMap(({ x, y }) => [x, y]),
        LEFT_WRIST,
        { atol: 0.05 },
      );
      // Two calls in flight at once: each submits its own frame.
      const overlapping = await Promise.all([track(), track()]);
      for (const hands of overlapping) {
        expectClose(
          wrists(hands).flatMap(({ x, y }) => [x, y]),
          LEFT_WRIST,
          { atol: 0.05 },
        );
      }
      await root.device.queue.onSubmittedWorkDone();
      expect(errors).toEqual([]);
    });

    it('follows the hand of the last of two calls made at once', async (ctx) => {
      requireFeature(ctx, root, 'shader-f16');
      const runner = await handTracker({
        maxHands: 1,
        palmSize: MARK_PALM_SIZE,
        landmarks: HAND_THAT_STAYS,
      });
      // Neither call knows of a hand yet: each finds the palm of its frame.
      const calls = [
        runner.trackHands(painted([LEFT_MARK])),
        runner.trackHands(painted([RIGHT_MARK])),
      ];
      expect(await Promise.all(calls)).toEqual([[], []]);
      // This frame has no palm: the hand is read where the second call
      // found one.
      const hands = await runner.trackHands(painted([]));
      expectClose(
        wrists(hands).map(({ x }) => x),
        [288 + MARK / 2],
        { atol: 0.05 },
      );
    });

    it('forgets the palm of a call that reset() was made during', async (ctx) => {
      requireFeature(ctx, root, 'shader-f16');
      const runner = await tracker();
      const call = runner.trackHands(painted([LEFT_MARK]));
      runner.reset();
      expect(await call).toEqual([]);
      expect(await runner.trackHands(painted([]))).toEqual([]);
    });

    // MediaPipe's palm detector asks for a border of zeros. Were the frame's
    // edge repeated, the red of this mark would fill the three cells above
    // the frame, each one more palm.
    it('finds no palm in the bars around a wide frame', async (ctx) => {
      requireFeature(ctx, root, 'shader-f16');
      const runner = await handTracker({
        maxHands: 4,
        palmSize: MARK_PALM_SIZE,
        landmarks: HAND_THAT_STAYS,
      });
      const picture = painted([[64, 0]]);
      await runner.trackHands(picture);
      const hands = await runner.trackHands(picture);
      // The mark's middle is (80, 16): the wrist as LEFT_WRIST, 64 higher.
      expectClose(
        wrists(hands).flatMap(({ x, y }) => [x, y]),
        [LEFT_WRIST[0]!, LEFT_WRIST[1]! - 64],
        { atol: 0.05 },
      );
    });

    it('finds a second hand while it follows one', async (ctx) => {
      requireFeature(ctx, root, 'shader-f16');
      const runner = await tracker();
      const one = painted([LEFT_MARK]);
      const two = painted([LEFT_MARK, RIGHT_MARK]);
      const found: Hand[][] = [];
      for (const picture of [one, one, two, two]) found.push(await runner.trackHands(picture));
      // The right palm shows on the third frame, and its hand on the fourth.
      expect(found.map((hands) => hands.length)).toEqual([0, 1, 1, 2]);
      expectClose(
        wrists(found[3]!).map(({ x }) => x),
        [64 + MARK / 2, 288 + MARK / 2],
        { atol: 0.05 },
      );
    });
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

  it.for<{ name: string; format: GPUTextureFormat; usage: number }>([
    { name: 'an sRGB texture', format: 'rgba8unorm-srgb', usage: GPUTextureUsage.TEXTURE_BINDING },
    {
      name: 'a texture without TEXTURE_BINDING',
      format: 'rgba8unorm',
      usage: GPUTextureUsage.COPY_DST,
    },
  ])('refuses $name as the frame', async ({ format, usage }, ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker();
    const texture = root.device.createTexture({ size: [WIDTH, HEIGHT], format, usage });
    onTestFinished(() => texture.destroy());
    // The message names the argument as trackHands does.
    await expect(runner.trackHands(texture)).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
      message: expect.stringMatching(/^frame: /),
    });
  });

  // The load runs each network once and refuses outputs no frame can give.
  it.for([
    { network: 'landmark model', tensor: 'landmarks.presence.bias' },
    { network: 'palm detector', tensor: 'palm.heads.1.box.bias' },
  ])('fails the load when the $network gives NaN', async ({ tensor }, ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    await expect(handTracker({ notANumber: tensor })).rejects.toMatchObject({
      code: 'EXECUTION_FAILED',
    });
    await handTracker({ notANumber: tensor, warmUp: false });
  });

  it.for([
    { palmThreshold: NaN },
    { palmThreshold: -1 },
    { presenceThreshold: 2 },
    { presenceThreshold: NaN },
  ])('refuses the options %o', async (options, ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker();
    const [name] = Object.keys(options);
    await expect(runner.trackHands(frame(1), options)).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
      message: expect.stringContaining(`${name}: `),
    });
  });

  it.each([0, 1.5, -1, 17, 1e9, NaN])('refuses maxHands %s', async (maxHands) => {
    await expect(handTracker({ maxHands })).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
      message: expect.stringContaining('maxHands: '),
    });
  });

  it('follows 16 hands', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    await handTracker({ maxHands: 16 });
  });

  it('keeps IDLE_READBACKS readback buffers after a burst of calls', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const made = vi.spyOn(root.device, 'createBuffer');
    const destroyed = vi.spyOn(GPUBuffer.prototype, 'destroy');
    onTestFinished(() => {
      vi.restoreAllMocks();
    });
    const readbacks = () =>
      made.mock.results
        .map((result): GPUBuffer => result.value)
        .filter((buffer) => buffer.usage & GPUBufferUsage.MAP_READ);
    const runner = await handTracker();
    const picture = frame(1);
    const burst = 24;
    await Promise.all(Array.from({ length: burst }, () => runner.trackHands(picture)));
    // Every call was in flight at once, each with a buffer of its own.
    expect(readbacks().length).toBe(burst);
    const kept = readbacks().filter((buffer) => !destroyed.mock.contexts.includes(buffer));
    expect(kept.length).toBe(IDLE_READBACKS);
    // The buffers kept serve the next calls: none is made for them.
    await Promise.all(Array.from({ length: IDLE_READBACKS }, () => runner.trackHands(picture)));
    expect(readbacks().length).toBe(burst);
  });

  it.for([
    { name: 'its first call', callsBefore: 0 },
    { name: 'a later call', callsBefore: 2 },
  ])('rejects $name when dispose() runs during it', async ({ callsBefore }, ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker();
    const errors = uncapturedGpuErrors();
    for (let call = 0; call < callsBefore; call++) await runner.trackHands(frame(call));
    const calls = [runner.trackHands(frame(7)), runner.trackHands(frame(8))];
    runner.dispose();
    for (const call of calls)
      await expect(call).rejects.toMatchObject({ code: 'RESOURCE_DISPOSED' });
    await root.device.queue.onSubmittedWorkDone();
    expect(errors).toEqual([]);
  });

  it('refuses a frame after dispose()', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const runner = await handTracker();
    runner.dispose();
    await expect(runner.trackHands(frame(1))).rejects.toMatchObject({
      code: 'RESOURCE_DISPOSED',
    });
  });
});
