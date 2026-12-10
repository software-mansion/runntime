/** The GPU side of MediaPipe Hands: both networks loaded, and one submit
 *  that crops the image for them, runs them and reads everything back.
 *  Every call submits before it returns, so calls can overlap. */

import {
  createRegionToChw,
  defaultRoot,
  evalValues,
  gpuExecutor,
  materialized,
  tensor3d,
  uploadF32,
  warmUp,
  withAsyncCompile,
  type F32Buffer,
  type LazyStateDict,
  type Value,
} from '../../core/internal.ts';
import type { ModelLoadOptions } from '../load.ts';
import { HandsModel } from './model.ts';
import {
  decodePalms,
  HAND_INPUT_SIZE,
  HAND_LANDMARKS,
  PALM_INPUT_SIZE,
  PALM_LEVELS,
  PALM_VALUES,
  palmAnchors,
  type HandRegion,
  type Palm,
} from './pipeline.ts';

/** What the landmark model read from one crop. */
export interface HandReading {
  /** x, y and z of the 21 landmarks: x and y from 0 to 1 across the crop,
   *  z the model's depth over the crop's width, from the wrist, smaller
   *  towards the camera. Over LANDMARK_DEPTH_SCALE it is on the scale of x. */
  readonly landmarks: Float32Array;
  /** How sure the model is that the crop holds a hand, 0 to 1. */
  readonly presence: number;
  /** 0 to 1: towards 1 for a right hand, as seen in a mirrored picture. */
  readonly handedness: number;
  /** x, y and z of the 21 landmarks in metres, from the hand's middle. */
  readonly worldLandmarks: Float32Array;
}

/** What one submit read. */
export interface HandsOutput {
  /** One reading per region, in the regions' order. */
  readonly hands: HandReading[];
  /** The palms in the image, in image pixels, best first. Empty when the
   *  submit did not look for palms. */
  readonly palms: Palm[];
}

export interface HandModels {
  /** Reads the landmarks in each of the first `maxHands` of `regions`, and
   *  with `findPalms` also finds the palms scored `palmThreshold` or more
   *  in the whole image.
   *  One submit, made before the call returns, and one readback. A call
   *  made while another is in flight is run after it. */
  run(
    source: GPUTexture | GPUExternalTexture,
    regions: readonly HandRegion[],
    findPalms: boolean,
    palmThreshold: number,
  ): Promise<HandsOutput>;
  dispose(): void;
}

const BYTES = Float32Array.BYTES_PER_ELEMENT;
const LANDMARK_VALUES = 3 * HAND_LANDMARKS.length;

/** f32 values one hand takes in the readback: landmarks, presence,
 *  handedness, world landmarks. */
const HAND_VALUES = LANDMARK_VALUES + 1 + 1 + LANDMARK_VALUES;

/** f32 values the palm detector takes: per level its scores, then its boxes. */
const PALM_SIZES = PALM_LEVELS.flatMap(({ stride, anchorsPerCell }) => {
  const cells = (PALM_INPUT_SIZE / stride) ** 2;
  return [anchorsPerCell * cells, anchorsPerCell * PALM_VALUES * cells];
});
const PALM_TOTAL = PALM_SIZES.reduce((sum, size) => sum + size, 0);

/** Readback buffers kept for the calls to come. A call in flight beyond
 *  them makes a buffer of its own and destroys it when it is done, so a
 *  burst of calls leaves no more than this many behind. */
export const IDLE_READBACKS = 4;

/** Loads both networks from one checkpoint. Needs `shader-f16`. */
export async function createHandModels(
  weights: LazyStateDict,
  opts: ModelLoadOptions & { maxHands: number },
): Promise<HandModels> {
  const root = defaultRoot();
  const { maxHands } = opts;
  const model = new HandsModel();
  const palmModel = model.palm;
  const handModel = model.landmarks;
  // One executor each: an executor records one forward pass.
  const palmExecutor = gpuExecutor(root);
  const handExecutor = gpuExecutor(root);
  const palmInput = uploadF32(root, new Float32Array(3 * PALM_INPUT_SIZE * PALM_INPUT_SIZE));
  const handInput = uploadF32(root, new Float32Array(3 * HAND_INPUT_SIZE * HAND_INPUT_SIZE));
  // As MediaPipe crops: the palm detector's input has 0 around the image,
  // a hand's square that leaves the image repeats the image's edge.
  const palmCrop = createRegionToChw(root, PALM_INPUT_SIZE);
  const handCrops = Array.from({ length: maxHands }, () =>
    createRegionToChw(root, HAND_INPUT_SIZE, { outside: 'edge' }),
  );
  // The image size, which only the palms need, then every hand, then the
  // palm detector's outputs.
  const sizeBytes = 2 * Uint32Array.BYTES_PER_ELEMENT;
  const handsAt = sizeBytes;
  const palmsAt = handsAt + maxHands * HAND_VALUES * BYTES;
  // Every call in flight reads back through a buffer of its own, so a call
  // can submit before the one before it has read. Up to IDLE_READBACKS are
  // used again once their call is done.
  const readbacks = new Set<GPUBuffer>();
  const idleReadbacks: GPUBuffer[] = [];
  const takeReadback = (): GPUBuffer => {
    const idle = idleReadbacks.pop();
    if (idle) return idle;
    const made = root.device.createBuffer({
      size: palmsAt + PALM_TOTAL * BYTES,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    readbacks.add(made);
    return made;
  };
  let disposed = false;
  const dispose = () => {
    disposed = true;
    model.dispose();
    palmInput.destroy();
    handInput.destroy();
    palmCrop.dispose();
    for (const crop of handCrops) crop.dispose();
    // A call in flight rejects: destroy() ends its pending map.
    for (const readback of readbacks) readback.destroy();
    palmExecutor.dispose();
    handExecutor.dispose();
  };
  try {
    await model.loadStateDict(weights, { onProgress: opts.onProgress });
    const record = (executor: typeof palmExecutor, forward: () => Value[]) => () =>
      executor.captureFrame(() => {
        const targets = forward();
        evalValues(targets, executor);
        return targets;
      });
    const recordPalm = record(palmExecutor, () =>
      palmModel
        .forward(materialized(tensor3d(3, PALM_INPUT_SIZE, PALM_INPUT_SIZE), palmInput))
        .flatMap(({ score, box }) => [score, box]),
    );
    const recordHand = record(handExecutor, () => {
      const out = handModel.forward(
        materialized(tensor3d(3, HAND_INPUT_SIZE, HAND_INPUT_SIZE), handInput),
      );
      return [out.landmarks, out.presence, out.handedness, out.worldLandmarks];
    });
    // The recording submit is the pipelines' first use, so it is warm-up work.
    const warm = opts.warmUp !== false;
    const palmFrame = warm ? withAsyncCompile(root.device, recordPalm) : recordPalm();
    await palmFrame.ready;
    const handFrame = warm ? withAsyncCompile(root.device, recordHand) : recordHand();
    await handFrame.ready;
    // Every crop shares the two crop pipelines.
    if (warm) await palmCrop.compile();

    const anchors = palmAnchors();
    // forward() ends every output in toChw or astype to f32.
    const buffers = (targets: readonly Value[]) =>
      targets.map((target) => root.unwrap(target.buffer as F32Buffer));
    const palmBuffers = buffers(palmFrame.targets);
    const handBuffers = buffers(handFrame.targets);
    const handSizes = [LANDMARK_VALUES, 1, 1, LANDMARK_VALUES];

    /** The palm detector's planes as decodePalms reads them: a cell's
     *  anchors together, PALM_VALUES per anchor. */
    const palmsFrom = (values: Float32Array, imageSize: readonly [number, number]) => {
      const boxes = new Float32Array((anchors.length / 2) * PALM_VALUES);
      const scores = new Float32Array(anchors.length / 2);
      let at = 0;
      let anchor = 0;
      for (const { stride, anchorsPerCell } of PALM_LEVELS) {
        const cells = (PALM_INPUT_SIZE / stride) ** 2;
        const scoresAt = at;
        const boxesAt = at + anchorsPerCell * cells;
        at = boxesAt + anchorsPerCell * PALM_VALUES * cells;
        for (let cell = 0; cell < cells; cell++) {
          for (let inCell = 0; inCell < anchorsPerCell; inCell++, anchor++) {
            scores[anchor] = values[scoresAt + inCell * cells + cell]!;
            for (let value = 0; value < PALM_VALUES; value++) {
              boxes[anchor * PALM_VALUES + value] =
                values[boxesAt + (inCell * PALM_VALUES + value) * cells + cell]!;
            }
          }
        }
      }
      // The detector read the smallest upright square around the image
      const [width, height] = imageSize;
      const scale = Math.max(width, height) / PALM_INPUT_SIZE;
      const toImage = (x: number, y: number) => ({
        x: (x - PALM_INPUT_SIZE / 2) * scale + width / 2,
        y: (y - PALM_INPUT_SIZE / 2) * scale + height / 2,
      });
      return (palmThreshold: number): Palm[] =>
        decodePalms(boxes, scores, anchors, palmThreshold).map((palm) => {
          const center = toImage(palm.xCenter, palm.yCenter);
          return {
            score: palm.score,
            xCenter: center.x,
            yCenter: center.y,
            width: palm.width * scale,
            height: palm.height * scale,
            keypoints: palm.keypoints.map(({ x, y }) => toImage(x, y)),
          };
        });
    };

    /** One submit: the values the landmark model gives for each of
     *  `regions`, HAND_VALUES per region, and with `findPalms` the palm
     *  detector's PALM_TOTAL values and the image's width and height. */
    const read = async (
      source: GPUTexture | GPUExternalTexture,
      regions: readonly HandRegion[],
      findPalms: boolean,
    ) => {
      const count = Math.min(regions.length, maxHands);
      const staging = takeReadback();
      try {
        // Recorded, given its regions and submitted before anything is
        // awaited: an external texture is alive only until this task ends,
        // and a crop's pass reads the region it has when it is submitted.
        const encoder = root.device.createCommandEncoder();
        for (let hand = 0; hand < count; hand++) {
          handCrops[hand]!.encode(encoder, source, handInput);
          handFrame.encodeReplay(encoder);
          let at = handsAt + hand * HAND_VALUES * BYTES;
          handBuffers.forEach((buffer, i) => {
            encoder.copyBufferToBuffer(buffer, 0, staging, at, handSizes[i]! * BYTES);
            at += handSizes[i]! * BYTES;
          });
        }
        if (findPalms) {
          palmCrop.encode(encoder, source, palmInput);
          palmFrame.encodeReplay(encoder);
          let at = palmsAt;
          palmBuffers.forEach((buffer, i) => {
            encoder.copyBufferToBuffer(buffer, 0, staging, at, PALM_SIZES[i]! * BYTES);
            at += PALM_SIZES[i]! * BYTES;
          });
          encoder.copyBufferToBuffer(root.unwrap(palmCrop.size), 0, staging, 0, sizeBytes);
        }
        for (let hand = 0; hand < count; hand++) handCrops[hand]!.setRegion(regions[hand]!);
        root.device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const bytes = staging.getMappedRange();
        const [width, height] = new Uint32Array(bytes, 0, 2);
        // slice() copies: the mapped range dies with unmap()
        return {
          imageSize: [width!, height!] as const,
          hands: new Float32Array(bytes, handsAt, count * HAND_VALUES).slice(),
          palms: new Float32Array(bytes, palmsAt, findPalms ? PALM_TOTAL : 0).slice(),
        };
      } finally {
        // dispose() has destroyed the buffer of a call it found in flight.
        if (!disposed) {
          if (idleReadbacks.length < IDLE_READBACKS) {
            if (staging.mapState === 'mapped') staging.unmap();
            idleReadbacks.push(staging);
          } else {
            readbacks.delete(staging);
            staging.destroy();
          }
        }
      }
    };

    if (warm) {
      // One run of each network, as the siblings make: a device that
      // cannot run them fails here, at load, and not with hands of zeros.
      const blank = root.device.createTexture({
        size: [1, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING,
      });
      try {
        const wholeImage = { xCenter: 0.5, yCenter: 0.5, size: 1, rotation: 0 };
        await warmUp(
          root.device,
          async () => (await read(blank, [wholeImage], false)).hands,
          'hand landmarks warm-up',
        );
        await warmUp(
          root.device,
          async () => (await read(blank, [], true)).palms,
          'palm detector warm-up',
        );
      } finally {
        blank.destroy();
      }
    }

    const run: HandModels['run'] = async (source, regions, findPalms, palmThreshold) => {
      const out = await read(source, regions, findPalms);
      const hands = Array.from({ length: out.hands.length / HAND_VALUES }, (_, hand) => {
        const values = out.hands.subarray(hand * HAND_VALUES, (hand + 1) * HAND_VALUES);
        return {
          landmarks: values.subarray(0, LANDMARK_VALUES).map((v) => v / HAND_INPUT_SIZE),
          presence: values[LANDMARK_VALUES]!,
          handedness: values[LANDMARK_VALUES + 1]!,
          worldLandmarks: values.subarray(LANDMARK_VALUES + 2),
        };
      });
      const palms = findPalms ? palmsFrom(out.palms, out.imageSize)(palmThreshold) : [];
      return { hands, palms };
    };
    return { run, dispose };
  } catch (err) {
    dispose();
    throw err;
  }
}
