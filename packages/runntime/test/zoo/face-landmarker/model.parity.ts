/** The landmark model of MediaPipe's face landmarker against LiteRT's run
 *  of the released file, on the reference's own model inputs. Landmarks are
 *  compared on the crops the reference finds a face in: without a face
 *  they are not a position of anything, and a runner drops them. */
import {
  evalValues,
  gpuExecutor,
  materialized,
  tensor3d,
  uploadF32,
} from '../../../src/core/internal.ts';
import { FaceLandmarksModel } from '../../../src/zoo/face-landmarker/model.ts';
import { FACE_INPUT_SIZE } from '../../../src/zoo/face-landmarker/pipeline.ts';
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
import { FACE_LANDMARKER_PARITY } from './parity.manifest.ts';

const { root } = await gpu();

/** The landmarks and the presence, after the sigmoid, of one reference
 *  input, `[3, 256, 256]`, both read in one submit. */
async function run(model: FaceLandmarksModel, input: Float32Array): Promise<Float32Array[]> {
  const executor = gpuExecutor(root);
  const pixels = uploadF32(root, input);
  try {
    const out = model.forward(materialized(tensor3d(3, FACE_INPUT_SIZE, FACE_INPUT_SIZE), pixels));
    const outputs = [out.landmarks, out.presence];
    const values = executor.readbackManyOnSubmit(outputs);
    evalValues(outputs, executor);
    const [landmarks, presence] = await values;
    return [landmarks!, presence!.map((raw) => 1 / (1 + Math.exp(-raw)))];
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

/** Landmarks, x, y and z each, with x and y counted from the crop's middle. */
const fromMiddle = (landmarks: Float32Array) =>
  landmarks.map((v, i) => (i % 3 === 2 ? v : v - FACE_INPUT_SIZE / 2));

const { family, settings } = FACE_LANDMARKER_PARITY;
const reference = await readTensors(`${family}/reference.safetensors`);
const { count } = FACE_LANDMARKER_PARITY.inputs;
const pixels = rows(reference.get('pixels')!, count);
const want = {
  landmarks: rows(reference.get('landmarks')!, count),
  presence: rows(reference.get('presence')!, count),
};
const present = <T>(perCrop: readonly T[]) =>
  perCrop.filter((_, i) => want.presence[i]![0]! >= settings.presence);

await runParity({
  manifest: FACE_LANDMARKER_PARITY,
  async load(_config, modelPath) {
    const model = new FaceLandmarksModel({ root });
    try {
      await model.loadStateDict(await openWeights(modelPath));
    } catch (err) {
      model.dispose();
      throw err;
    }
    return model;
  },
  async measure(model): Promise<Measured> {
    const got: { [Output in keyof typeof want]: Float32Array[] } = { landmarks: [], presence: [] };
    for (const input of pixels) {
      const [landmarks, presence] = await run(model, input);
      got.landmarks.push(landmarks!);
      got.presence.push(presence!);
    }
    const landmarks = [present(got.landmarks), present(want.landmarks)] as const;
    // Without this a reference with no face would pass on no comparison.
    if (landmarks[1].length !== settings.faceCrops) {
      throw new Error(
        `${landmarks[1].length} reference crops hold a face, the manifest says ${settings.faceCrops}`,
      );
    }
    const landmarksCosineDistance = over(
      ...landmarks,
      (a, b) => 1 - cosine(fromMiddle(a), fromMiddle(b)),
    );
    const presenceError = over(got.presence, want.presence, maxAbsError);
    return {
      cells: {
        'landmarks: 1 − cos, from the middle (mean / p99 / max)':
          summaryCell(landmarksCosineDistance),
        'landmarks: max error, pixels (mean / p99 / max)': summaryCell(
          over(...landmarks, maxAbsError),
        ),
        'crops with a face': `${landmarks[0].length} of ${count}`,
        'presence: error (mean / p99 / max)': summaryCell(presenceError),
      },
      metrics: {
        landmarksCosineDistance: landmarksCosineDistance.max,
        presenceError: presenceError.max,
      },
    };
  },
  broken: {
    label: 'the first conv reversed',
    weights: (modelPath) => reversedWeights(modelPath, 'stem.conv.weight'),
  },
});
