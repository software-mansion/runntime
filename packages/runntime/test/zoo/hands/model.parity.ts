/** The two networks of MediaPipe Hands against the LiteRT run of the
 *  released files, on the same seeded input. */
import { describe, expect, inject, it } from 'vitest';
import { uploadF32 } from '../../../src/core/gpu/buffers.ts';
import { evalValues, gpuExecutor } from '../../../src/core/gpu/eval.ts';
import { materialized, tensor3d, type Value } from '../../../src/core/graph/value.ts';
import { fromSafetensors } from '../../../src/core/weights/safetensors.ts';
import { HandLandmarksModel, PalmDetectorModel } from '../../../src/zoo/hands/model.ts';
import {
  HAND_INPUT_SIZE,
  PALM_INPUT_SIZE,
  PALM_LEVELS,
  PALM_VALUES,
} from '../../../src/zoo/hands/pipeline.ts';
import { gpu } from '../../gpu.ts';
import { readTensors } from '../../parity/harness.ts';

const { root } = await gpu();
const reference = await readTensors('hands/reference.safetensors');
const weights = (name: string) =>
  fromSafetensors(`/@fs${inject('parityDir')}/hands/${name}.safetensors`);

/** The reference input, stored row by row with the channels last, as the
 *  `[3, size, size]` image the models read. */
function image(name: string, size: number) {
  const pixels = reference.get(name)!;
  const planes = new Float32Array(3 * size * size);
  for (let pixel = 0; pixel < size * size; pixel++) {
    for (let channel = 0; channel < 3; channel++) {
      planes[channel * size * size + pixel] = pixels[pixel * 3 + channel]!;
    }
  }
  return materialized(tensor3d(3, size, size), uploadF32(root, planes));
}

/** Every output of one forward pass, read in one submit. */
function read(outputs: readonly Value[]): Promise<Float32Array[]> {
  const executor = gpuExecutor(root);
  const values = executor.readbackManyOnSubmit(outputs);
  evalValues(outputs, executor);
  return values.finally(() => executor.dispose());
}

/** The largest difference between two arrays of one length. */
function maxError(got: ArrayLike<number>, want: ArrayLike<number>): number {
  expect(got.length).toBe(want.length);
  let worst = 0;
  for (let i = 0; i < want.length; i++) worst = Math.max(worst, Math.abs(got[i]! - want[i]!));
  return worst;
}

describe('MediaPipe Hands', () => {
  it('finds the palm scores and boxes LiteRT finds', async () => {
    const model = new PalmDetectorModel({ root });
    await model.loadStateDict(await weights('hand_detector'));
    const levels = model.forward(image('hand_detector.input', PALM_INPUT_SIZE));
    const wantBoxes = reference.get('hand_detector.Identity')!;
    const wantScores = reference.get('hand_detector.Identity_1')!;
    const maps = await read(levels.flatMap(({ score, box }) => [score, box]));
    let anchor = 0;
    let scoreError = 0;
    let boxError = 0;
    for (const [i, { stride, anchorsPerCell }] of PALM_LEVELS.entries()) {
      const cells = (PALM_INPUT_SIZE / stride) ** 2;
      const scores = maps[2 * i]!;
      const boxes = maps[2 * i + 1]!;
      // LiteRT lists a cell's anchors together, the model one plane per value
      for (let cell = 0; cell < cells; cell++) {
        for (let at = 0; at < anchorsPerCell; at++, anchor++) {
          scoreError = Math.max(
            scoreError,
            Math.abs(scores[at * cells + cell]! - wantScores[anchor]!),
          );
          for (let value = 0; value < PALM_VALUES; value++) {
            boxError = Math.max(
              boxError,
              Math.abs(
                boxes[(at * PALM_VALUES + value) * cells + cell]! -
                  wantBoxes[anchor * PALM_VALUES + value]!,
              ),
            );
          }
        }
      }
    }
    console.log('palm detector', { scoreError, boxError });
    // Raw scores span −16 to −3 and box values ±130 pixels on this input.
    // The model runs in f16 and LiteRT in f32: the limits are twice what
    // that rounding gives here, 0.13 and 0.58
    expect(scoreError).toBeLessThan(0.25);
    expect(boxError).toBeLessThan(1);
    model.dispose();
  });

  it('finds the landmarks LiteRT finds', async () => {
    const model = new HandLandmarksModel({ root });
    await model.loadStateDict(await weights('hand_landmarks'));
    const out = model.forward(image('hand_landmarks_detector.input', HAND_INPUT_SIZE));
    const [landmarks, presence, handedness, worldLandmarks] = await read([
      out.landmarks,
      out.presence,
      out.handedness,
      out.worldLandmarks,
    ]);
    const errors = {
      landmarks: maxError(landmarks!, reference.get('hand_landmarks_detector.Identity')!),
      presence: maxError(presence!, reference.get('hand_landmarks_detector.Identity_1')!),
      handedness: maxError(handedness!, reference.get('hand_landmarks_detector.Identity_2')!),
      worldLandmarks: maxError(
        worldLandmarks!,
        reference.get('hand_landmarks_detector.Identity_3')!,
      ),
    };
    console.log('hand landmarks', errors);
    // Landmarks are pixels of a 224 pixel crop, world landmarks metres
    expect(errors.landmarks).toBeLessThan(1);
    expect(errors.presence).toBeLessThan(0.01);
    expect(errors.handedness).toBeLessThan(0.01);
    expect(errors.worldLandmarks).toBeLessThan(0.002);
    model.dispose();
  });
});
