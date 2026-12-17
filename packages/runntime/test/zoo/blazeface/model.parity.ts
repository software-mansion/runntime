/** BlazeFace against LiteRT's run of the released file, on the reference's
 *  own model inputs. */
import {
  evalValues,
  gpuExecutor,
  materialized,
  tensor3d,
  uploadF32,
} from '../../../src/core/internal.ts';
import { BlazeFaceModel } from '../../../src/zoo/blazeface/model.ts';
import { FACE_INPUT_SIZE, FACE_LEVELS, FACE_VALUES } from '../../../src/zoo/blazeface/pipeline.ts';
import { openWeights } from '../../../src/zoo/load.ts';
import {
  decodeDetections,
  ssdAnchors,
  ssdOutputsByAnchor,
  type SsdDetection,
} from '../../../src/zoo/shared/ssd.ts';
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
import { BLAZEFACE_PARITY } from './parity.manifest.ts';

const { root } = await gpu();

/** The detector's scores and boxes for one reference input,
 *  `[3, 128, 128]`, both by anchor as LiteRT lists them. */
async function run(
  model: BlazeFaceModel,
  input: Float32Array,
): Promise<{ scores: Float32Array; boxes: Float32Array }> {
  const executor = gpuExecutor(root);
  const pixels = uploadF32(root, input);
  try {
    const outputs = model
      .forward(materialized(tensor3d(3, FACE_INPUT_SIZE, FACE_INPUT_SIZE), pixels))
      .flatMap(({ score, box }) => [score, box]);
    const read = executor.readbackManyOnSubmit(outputs);
    evalValues(outputs, executor);
    const values = await read;
    const joined = new Float32Array(values.reduce((sum, value) => sum + value.length, 0));
    let at = 0;
    for (const value of values) {
      joined.set(value, at);
      at += value.length;
    }
    return ssdOutputsByAnchor(joined, FACE_INPUT_SIZE, FACE_LEVELS, FACE_VALUES);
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
 *  face, and that shared level would hide a difference. */
function centered(scores: Float32Array): Float32Array {
  const mean = scores.reduce((sum, v) => sum + v, 0) / scores.length;
  return scores.map((v) => v - mean);
}

const { family, settings } = BLAZEFACE_PARITY;
const reference = await readTensors(`${family}/reference.safetensors`);
const { count } = BLAZEFACE_PARITY.inputs;
const pixels = rows(reference.get('pixels')!, count);
const wantScores = rows(reference.get('scores')!, count);
const wantBoxes = rows(reference.get('boxes')!, count);
const anchors = ssdAnchors(FACE_INPUT_SIZE, FACE_LEVELS);

/** Raw scores as MediaPipe turns them into a confidence from 0 to 1: cut
 *  to 100, its score_clipping_thresh, then through the sigmoid. */
const confidence = (scores: Float32Array) =>
  scores.map((score) => 1 / (1 + Math.exp(-Math.min(Math.max(score, -100), 100))));

/** The faces of every input, by its scores and boxes, in input pixels. */
const facesOf = (scores: readonly Float32Array[], boxes: readonly Float32Array[]) =>
  scores.map((ofImage, i) => decodeDetections(boxes[i]!, ofImage, anchors, settings.confidence));

/** The box and the landmarks of a face as numbers. */
const positions = ({ xCenter, yCenter, width, height, keypoints }: SsdDetection) => [
  xCenter,
  yCenter,
  width,
  height,
  ...keypoints.flatMap(({ x, y }) => [x, y]),
];

/** How far the faces of one image are from the reference's, as a share of
 *  the input's size. Infinite when their numbers differ. */
function faceError(got: readonly SsdDetection[], want: readonly SsdDetection[]): number {
  if (got.length !== want.length) return Infinity;
  const far = got.flatMap((face, i) => {
    const there = positions(want[i]!);
    return positions(face).map((value, at) => Math.abs(value - there[at]!));
  });
  return Math.max(0, ...far) / FACE_INPUT_SIZE;
}

const wantFaces = facesOf(wantScores, wantBoxes);
const withAFace = <T>(perImage: readonly T[]) =>
  perImage.filter((_, i) => wantFaces[i]!.length > 0);

await runParity({
  manifest: BLAZEFACE_PARITY,
  async load(_config, modelPath) {
    const model = new BlazeFaceModel({ root });
    try {
      await model.loadStateDict(await openWeights(modelPath));
    } catch (err) {
      model.dispose();
      throw err;
    }
    return model;
  },
  async measure(model): Promise<Measured> {
    const scores: Float32Array[] = [];
    const boxes: Float32Array[] = [];
    for (const input of pixels) {
      const found = await run(model, input);
      scores.push(found.scores);
      boxes.push(found.boxes);
    }
    // Without this a reference with no face would compare scores only
    // where there is nothing to find.
    const want = withAFace(wantFaces);
    if (want.length !== settings.imagesWithAFace) {
      throw new Error(
        `${want.length} reference images hold a face, the manifest says ${settings.imagesWithAFace}`,
      );
    }
    const faces = facesOf(scores, boxes);
    const scoreCosineDistance = over(scores, wantScores, (got, want) =>
      cosineDistance(centered(got), centered(want)),
    );
    const boxCosineDistance = over(boxes, wantBoxes, cosineDistance);
    const confidenceError = over(scores, wantScores, (got, want) =>
      maxAbsError(confidence(got), confidence(want)),
    );
    const faceErrors = summarize(withAFace(faces).map((got, i) => faceError(got, want[i]!)));
    return {
      cells: {
        'scores: 1 − cos, centered (mean / p99 / max)': summaryCell(scoreCosineDistance),
        'scores: max error (mean / p99 / max)': summaryCell(over(scores, wantScores, maxAbsError)),
        'boxes: 1 − cos (mean / p99 / max)': summaryCell(boxCosineDistance),
        'boxes: max error, pixels (mean / p99 / max)': summaryCell(
          over(boxes, wantBoxes, maxAbsError),
        ),
        'confidence: error (mean / p99 / max)': summaryCell(confidenceError),
        'images with a face': `${faces.filter((found) => found.length > 0).length} of ${count}, the reference ${want.length}`,
        'faces: error, share of the input (mean / p99 / max)': summaryCell(faceErrors),
      },
      metrics: {
        scoreCosineDistance: scoreCosineDistance.max,
        boxCosineDistance: boxCosineDistance.max,
        confidenceError: confidenceError.max,
        faceError: faceErrors.max,
      },
    };
  },
  broken: {
    label: 'the first conv reversed',
    weights: (modelPath) => reversedWeights(modelPath, 'stem.conv.weight'),
  },
});
