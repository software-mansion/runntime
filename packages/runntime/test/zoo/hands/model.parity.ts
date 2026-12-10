/** The two networks of MediaPipe Hands against LiteRT's run of the released
 *  files, each on the reference's own model inputs. Landmarks are compared
 *  on the crops the reference finds a hand in: without a hand they are not
 *  a position of anything, and the runner drops them. */
import {
  evalValues,
  gpuExecutor,
  materialized,
  tensor3d,
  uploadF32,
  type Value,
} from '../../../src/core/internal.ts';
import { HandsModel } from '../../../src/zoo/hands/model.ts';
import {
  HAND_INPUT_SIZE,
  PALM_INPUT_SIZE,
  PALM_LEVELS,
  PALM_VALUES,
} from '../../../src/zoo/hands/pipeline.ts';
import { openWeights } from '../../../src/zoo/load.ts';
import { gpu } from '../../gpu.ts';
import {
  readTensors,
  reversedWeights,
  rows,
  runParity,
  summaryCell,
  type Measured,
} from '../../parity/harness.ts';
import { cosine, maxAbsError, summarize } from '../../parity/metrics.ts';
import { HANDS_LANDMARKS_PARITY, HANDS_PALM_PARITY } from './parity.manifest.ts';

const { root } = await gpu();

async function load(modelPath: Parameters<typeof openWeights>[0]): Promise<HandsModel> {
  const model = new HandsModel({ root });
  try {
    await model.loadStateDict(await openWeights(modelPath));
  } catch (err) {
    model.dispose();
    throw err;
  }
  return model;
}

/** What `forward` gives for one reference input, `[3, size, size]`, every
 *  output read in one submit. */
async function run(
  input: Float32Array,
  size: number,
  forward: (image: Value) => Value[],
): Promise<Float32Array[]> {
  const executor = gpuExecutor(root);
  const pixels = uploadF32(root, input);
  try {
    const outputs = forward(materialized(tensor3d(3, size, size), pixels));
    const values = executor.readbackManyOnSubmit(outputs);
    evalValues(outputs, executor);
    return await values;
  } finally {
    executor.dispose();
    pixels.destroy();
  }
}

/** The mean / p99 / max of `distance` over the inputs. */
const over = (
  got: readonly Float32Array[],
  want: readonly Float32Array[],
  distance: (got: Float32Array, want: Float32Array) => number,
) => summarize(got.map((values, i) => distance(values, want[i]!)));

const cosineDistance = (got: Float32Array, want: Float32Array) => 1 - cosine(got, want);

/** Raw scores with their mean subtracted: nearly every anchor holds no
 *  palm, and that shared level would hide a difference. */
function centered(scores: Float32Array): Float32Array {
  const mean = scores.reduce((sum, v) => sum + v, 0) / scores.length;
  return scores.map((v) => v - mean);
}

/** Landmarks, x, y and z each, with x and y counted from the crop's middle. */
const fromMiddle = (landmarks: Float32Array) =>
  landmarks.map((v, i) => (i % 3 === 2 ? v : v - HAND_INPUT_SIZE / 2));

/** The palm detector's maps as LiteRT lists them: the anchors level by
 *  level and cell by cell, a cell's anchors together. `maps` holds one
 *  plane per anchor and value, `[anchors · values, cells, cells]`. */
function byAnchor(maps: readonly Float32Array[], values: number): Float32Array {
  const out: number[] = [];
  PALM_LEVELS.forEach(({ stride, anchorsPerCell }, level) => {
    const cells = (PALM_INPUT_SIZE / stride) ** 2;
    for (let cell = 0; cell < cells; cell++) {
      for (let plane = 0; plane < anchorsPerCell * values; plane++) {
        out.push(maps[level]![plane * cells + cell]!);
      }
    }
  });
  return Float32Array.from(out);
}

{
  const { family } = HANDS_PALM_PARITY;
  const reference = await readTensors(`${family}/reference.safetensors`);
  const { count } = HANDS_PALM_PARITY.inputs;
  const pixels = rows(reference.get('pixels')!, count);
  const wantScores = rows(reference.get('scores')!, count);
  const wantBoxes = rows(reference.get('boxes')!, count);

  await runParity({
    manifest: HANDS_PALM_PARITY,
    load: (_config, modelPath) => load(modelPath),
    async measure(model): Promise<Measured> {
      const scores: Float32Array[] = [];
      const boxes: Float32Array[] = [];
      for (const input of pixels) {
        const maps = await run(input, PALM_INPUT_SIZE, (image) =>
          model.palm.forward(image).flatMap(({ score, box }) => [score, box]),
        );
        scores.push(byAnchor([maps[0]!, maps[2]!], 1));
        boxes.push(byAnchor([maps[1]!, maps[3]!], PALM_VALUES));
      }
      const scoreCosineDistance = over(scores, wantScores, (got, want) =>
        cosineDistance(centered(got), centered(want)),
      );
      const boxCosineDistance = over(boxes, wantBoxes, cosineDistance);
      return {
        cells: {
          'scores: 1 − cos, centered (mean / p99 / max)': summaryCell(scoreCosineDistance),
          'scores: max error (mean / p99 / max)': summaryCell(
            over(scores, wantScores, maxAbsError),
          ),
          'boxes: 1 − cos (mean / p99 / max)': summaryCell(boxCosineDistance),
          'boxes: max error, pixels (mean / p99 / max)': summaryCell(
            over(boxes, wantBoxes, maxAbsError),
          ),
        },
        metrics: {
          scoreCosineDistance: scoreCosineDistance.max,
          boxCosineDistance: boxCosineDistance.max,
        },
      };
    },
    broken: {
      label: 'the first conv reversed',
      weights: (modelPath) => reversedWeights(modelPath, 'palm.stem.conv.weight'),
    },
  });
}

{
  const { family } = HANDS_LANDMARKS_PARITY;
  const reference = await readTensors(`${family}/reference.safetensors`);
  const { count } = HANDS_LANDMARKS_PARITY.inputs;
  const pixels = rows(reference.get('pixels')!, count);
  const want = {
    landmarks: rows(reference.get('landmarks')!, count),
    presence: rows(reference.get('presence')!, count),
    handedness: rows(reference.get('handedness')!, count),
    worldLandmarks: rows(reference.get('worldLandmarks')!, count),
  };
  const present = <T>(perCrop: readonly T[]) =>
    perCrop.filter((_, i) => want.presence[i]![0]! >= HANDS_LANDMARKS_PARITY.settings.presence);

  await runParity({
    manifest: HANDS_LANDMARKS_PARITY,
    load: (_config, modelPath) => load(modelPath),
    async measure(model): Promise<Measured> {
      const got: { [Output in keyof typeof want]: Float32Array[] } = {
        landmarks: [],
        presence: [],
        handedness: [],
        worldLandmarks: [],
      };
      for (const input of pixels) {
        const [landmarks, presence, handedness, worldLandmarks] = await run(
          input,
          HAND_INPUT_SIZE,
          (image) => {
            const out = model.landmarks.forward(image);
            return [out.landmarks, out.presence, out.handedness, out.worldLandmarks];
          },
        );
        got.landmarks.push(landmarks!);
        got.presence.push(presence!);
        got.handedness.push(handedness!);
        got.worldLandmarks.push(worldLandmarks!);
      }
      const landmarks = [present(got.landmarks), present(want.landmarks)] as const;
      // Without this a reference with no hand would pass on no comparison.
      const { handCrops } = HANDS_LANDMARKS_PARITY.settings;
      if (landmarks[1].length !== handCrops) {
        throw new Error(
          `${landmarks[1].length} reference crops hold a hand, the manifest says ${handCrops}`,
        );
      }
      const worldLandmarks = [present(got.worldLandmarks), present(want.worldLandmarks)] as const;
      const landmarksCosineDistance = over(...landmarks, (a, b) =>
        cosineDistance(fromMiddle(a), fromMiddle(b)),
      );
      const worldCosineDistance = over(...worldLandmarks, cosineDistance);
      const presenceError = over(got.presence, want.presence, maxAbsError);
      const handednessError = over(present(got.handedness), present(want.handedness), maxAbsError);
      const handednessErrorEveryCrop = over(got.handedness, want.handedness, maxAbsError);
      return {
        cells: {
          'landmarks: 1 − cos, from the middle (mean / p99 / max)':
            summaryCell(landmarksCosineDistance),
          'landmarks: max error, pixels (mean / p99 / max)': summaryCell(
            over(...landmarks, maxAbsError),
          ),
          'world landmarks: 1 − cos (mean / p99 / max)': summaryCell(worldCosineDistance),
          'world landmarks: max error, metres (mean / p99 / max)': summaryCell(
            over(...worldLandmarks, maxAbsError),
          ),
          'crops with a hand': `${landmarks[0].length} of ${count}`,
          'presence: error (mean / p99 / max)': summaryCell(presenceError),
          'handedness on the crops with a hand: error (mean / p99 / max)':
            summaryCell(handednessError),
          'handedness on every crop: error (mean / p99 / max)':
            summaryCell(handednessErrorEveryCrop),
        },
        metrics: {
          landmarksCosineDistance: landmarksCosineDistance.max,
          worldCosineDistance: worldCosineDistance.max,
          presenceError: presenceError.max,
          handednessError: handednessError.max,
          handednessErrorEveryCrop: handednessErrorEveryCrop.max,
        },
      };
    },
    broken: {
      label: 'the first conv reversed',
      weights: (modelPath) => reversedWeights(modelPath, 'landmarks.stem.conv.weight'),
    },
  });
}
