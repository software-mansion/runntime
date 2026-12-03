/** What the YOLO26 parity tests of the three tasks share. Level A compares
 *  what the head gives, for the reference's own model input, on the anchors
 *  the reference keeps, the way level B compares results: boxes by IoU,
 *  keypoints by OKS, masks by IoU, and which anchors are kept. Level B
 *  compares the boxes the task's runner finds in the image, and what the
 *  task adds to a box. */
import type { ImageBuffer } from '../../../src/zoo/index.ts';
import { openWeights, type ModelPath } from '../../../src/zoo/load.ts';
import {
  createDetector,
  type Detector,
  type DetectorOutput,
} from '../../../src/zoo/yolo26/detector.ts';
import {
  loadBoth,
  readImage,
  readJson,
  readTensors,
  reversedWeights,
  rows,
  runParity,
  summaryCell,
  type Loaded,
  type Measured,
} from '../../parity/harness.ts';
import type { ModelConfig, ParityManifest } from '../../parity/manifest.ts';
import {
  cosine,
  iou,
  maskIou,
  matchBoxes,
  oks,
  summarize,
  type Box,
} from '../../parity/metrics.ts';

/** The score the runners are asked to keep boxes from: their default. An
 *  anchor the reference scores at least this is one it keeps. */
export const CONFIDENCE = 0.3;
/** The least overlap of a box or a mask with its pair in the reference. */
export const IOU = 0.95;
/** The least similarity of a person's keypoints to the reference's. */
export const OKS = 0.95;
/** The visibility from which the reference's keypoint is compared. */
export const VISIBLE = 0.5;
/** The share of a box's area OKS takes as the object's area, as
 *  ultralytics' pose validation does. */
export const OKS_AREA = 0.53;

/** A box a runner found, in pixels of the image. */
interface Found extends Box {
  readonly score: number;
  readonly classId: number;
}

/** A box of the reference in pixels of the image, x1, y1, x2, y2, with what
 *  its task adds: the mask at the image's size as run lengths, row by row,
 *  zeros first, and the coefficients it comes from, or the keypoints as x,
 *  y and visibility. */
interface Wanted {
  readonly box: readonly [number, number, number, number];
  readonly score: number;
  readonly classId: number;
  readonly mask?: readonly number[];
  readonly coefficients?: readonly number[];
  readonly keypoints?: readonly (readonly [number, number, number])[];
}

/** Where the reference places an image in the model input: top, left,
 *  height and width, in pixels of the input. */
export type Placed = readonly [top: number, left: number, height: number, width: number];

/** A box found and the reference's box it pairs with, in their image. */
interface Pair<F extends Found> {
  readonly got: F;
  readonly want: Wanted;
  readonly image: ImageBuffer;
  /** Set for the task with masks: where the image is in the model input,
   *  and the reference's prototypes for it. */
  readonly placed?: Placed;
  readonly protos?: Float32Array;
}

/** A report cell of the mean, 99th percentile and max of `values`. */
export const cell = (values: readonly number[]) =>
  values.length === 0 ? 'none' : summaryCell(summarize(values));

/** The share of `values` that is not at least `least`. */
export const under = (values: readonly number[], least: number) =>
  values.filter((value) => !(value >= least)).length / values.length;

/** A report cell of the mean and min of `values`. */
export const leastCell = (values: readonly number[]) =>
  values.length === 0
    ? 'none'
    : `${summarize(values).mean.toFixed(4)} / ${Math.min(...values).toFixed(4)}`;

/** A report cell of how many of `values` are not at least `least`. */
export const underCell = (values: readonly number[], least: number) =>
  `${values.filter((value) => !(value >= least)).length} of ${values.length}`;

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** The model input of every image, the same for every task and size. */
let sharedPixels: Promise<Float32Array | Int32Array> | undefined;
async function pixelsOf(images: number, inputSize: number): Promise<Float32Array[]> {
  const pixels = await (sharedPixels ??= readTensors('yolo26/pixels.safetensors').then((file) =>
    file.get('pixels')!,
  ));
  if (pixels.length !== images * 3 * inputSize * inputSize) {
    throw new Error(
      `yolo26/pixels.safetensors holds ${pixels.length} values, not ${images} images of 3 × ${inputSize} × ${inputSize}`,
    );
  }
  return rows(pixels, images);
}

/** What the head gives for one image, by its name in the reference, each
 *  as [channels, anchors]: the levels' channels joined over the levels. */
function raw({ levels, proto }: DetectorOutput, classes: number): Record<string, Float32Array> {
  const anchors = levels.reduce((sum, { h, w }) => sum + h * w, 0);
  const channels = levels[0]!.data.length / (levels[0]!.h * levels[0]!.w);
  const join = (from: number, to: number) => {
    const out = new Float32Array((to - from) * anchors);
    let offset = 0;
    for (let channel = from; channel < to; channel++) {
      for (const { data, h, w } of levels) {
        out.set(data.subarray(channel * h * w, (channel + 1) * h * w), offset);
        offset += h * w;
      }
    }
    return out;
  };
  const extra = join(4 + classes, channels);
  return {
    boxes: join(0, 4),
    scores: join(4, 4 + classes),
    ...(proto ? { coefficients: extra, protos: proto.data } : {}),
    ...(!proto && extra.length > 0 ? { keypoints: extra } : {}),
  };
}

/** How far the head's outputs are from the reference's on the anchors that
 *  matter, over the images. */
interface HeadErrors {
  /** Of each anchor the reference keeps, the IoU of its box with the
   *  reference's. */
  readonly boxes: number[];
  /** Of each anchor the reference keeps, the largest error of its four
   *  box edges, in grid cells. */
  readonly edges: number[];
  /** Of each anchor either side keeps, the largest difference of a class
   *  probability. */
  readonly scores: number[];
  /** The classes of an anchor each side keeps, from CONFIDENCE up as the
   *  reference keeps them, added up over the anchors and both sides. */
  kept: number;
  /** Of those, the ones the other side does not keep and the reference
   *  scores a near-tie margin or more from CONFIDENCE. */
  changed: number;
  /** Of those, the ones the other side does not keep and the reference
   *  scores within the near-tie margin of CONFIDENCE. */
  nearTies: number;
  /** Of each anchor the reference keeps with a keypoint it sees, the OKS
   *  of its keypoints with the reference's. */
  readonly poses: number[];
  /** Of each keypoint the reference sees on an anchor it keeps, the
   *  distance to the reference's, in grid cells. */
  readonly positions: number[];
  /** Of each keypoint of an anchor the reference keeps, the difference of
   *  its visibility. */
  readonly visibilities: number[];
  /** Of those keypoints, the ones only one side sees. */
  unseen: number;
  /** Of each anchor the reference keeps, the IoU of the mask its
   *  coefficients and the prototypes give with the reference's, both in
   *  the reference's box. Without an anchor whose masks are both empty. */
  readonly overlaps: number[];
}

/** Adds one image to `errors`: `got` and `want` are the head's outputs by
 *  name, `output` what `got` comes from. An anchor the reference keeps is
 *  one it keeps a class of. A class only one side keeps is a near-tie when
 *  the reference scores it within `nearTie` of CONFIDENCE. */
function compareHead(
  errors: HeadErrors,
  got: Readonly<Record<string, Float32Array>>,
  want: Readonly<Record<string, Float32Array>>,
  { levels, proto }: DetectorOutput,
  classes: number,
  inputSize: number,
  nearTie: number,
): void {
  const anchors = got.boxes!.length / 4;
  let anchor = 0;
  for (const { h, w, stride } of levels) {
    for (let position = 0; position < h * w; position++, anchor++) {
      const a = anchor;
      const value = (of: Readonly<Record<string, Float32Array>>, name: string, channel: number) =>
        of[name]![channel * anchors + a]!;
      const difference = (name: string, channel: number) =>
        value(got, name, channel) - value(want, name, channel);
      let gotKeeps = false;
      let wantKeeps = false;
      let error = 0;
      for (let c = 0; c < classes; c++) {
        const g = sigmoid(value(got, 'scores', c));
        const v = sigmoid(value(want, 'scores', c));
        error = Math.max(error, Math.abs(g - v));
        gotKeeps ||= g >= CONFIDENCE;
        wantKeeps ||= v >= CONFIDENCE;
        errors.kept += Number(g >= CONFIDENCE) + Number(v >= CONFIDENCE);
        if (g >= CONFIDENCE === v >= CONFIDENCE) continue;
        if (Math.abs(v - CONFIDENCE) < nearTie) errors.nearTies++;
        else errors.changed++;
      }
      if (wantKeeps || gotKeeps) errors.scores.push(error);
      if (!wantKeeps) continue;

      // The box around the anchor, in grid cells.
      const box = (of: Readonly<Record<string, Float32Array>>) => ({
        xmin: -value(of, 'boxes', 0),
        ymin: -value(of, 'boxes', 1),
        xmax: value(of, 'boxes', 2),
        ymax: value(of, 'boxes', 3),
      });
      const wanted = box(want);
      errors.boxes.push(iou(box(got), wanted));
      errors.edges.push(
        Math.max(...[0, 1, 2, 3].map((edge) => Math.abs(difference('boxes', edge)))),
      );

      if (want.keypoints) {
        const points = want.keypoints.length / anchors / 3;
        const keypoints = (of: Readonly<Record<string, Float32Array>>) =>
          Array.from({ length: points }, (_, k) => ({
            x: value(of, 'keypoints', 3 * k),
            y: value(of, 'keypoints', 3 * k + 1),
            visibility: sigmoid(value(of, 'keypoints', 3 * k + 2)),
          }));
        const [gotPoints, wantPoints] = [keypoints(got), keypoints(want)];
        const seen = wantPoints.map(({ visibility }) => visibility >= VISIBLE);
        wantPoints.forEach((point, k) => {
          const other = gotPoints[k]!;
          errors.visibilities.push(Math.abs(other.visibility - point.visibility));
          if (other.visibility >= VISIBLE !== seen[k]) errors.unseen++;
          if (seen[k]) errors.positions.push(Math.hypot(other.x - point.x, other.y - point.y));
        });
        if (seen.some(Boolean)) {
          const area = (wanted.xmax - wanted.xmin) * (wanted.ymax - wanted.ymin);
          errors.poses.push(oks(gotPoints, wantPoints, seen, OKS_AREA * area));
        }
      }

      if (proto) {
        // The reference's box in prototype cells. A cell is in the box from
        // its index, as in ultralytics' crop_mask.
        const cells = stride / (inputSize / proto.w);
        const within = (from: number, to: number, most: number) =>
          [Math.max(0, Math.ceil(from * cells)), Math.min(most, Math.ceil(to * cells))] as const;
        const [x1, x2] = within(
          (position % w) + 0.5 + wanted.xmin,
          (position % w) + 0.5 + wanted.xmax,
          proto.w,
        );
        const [y1, y2] = within(
          Math.floor(position / w) + 0.5 + wanted.ymin,
          Math.floor(position / w) + 0.5 + wanted.ymax,
          proto.h,
        );
        const size = proto.h * proto.w;
        const mask = (of: Readonly<Record<string, Float32Array>>) => {
          const coefficients = of.coefficients!;
          const out: number[] = [];
          for (let y = y1; y < y2; y++) {
            for (let x = x1; x < x2; x++) {
              let sum = 0;
              for (let c = 0; c < coefficients.length / anchors; c++) {
                sum += coefficients[c * anchors + a]! * of.protos![c * size + y * proto.w + x]!;
              }
              out.push(sum > 0 ? 1 : 0);
            }
          }
          return out;
        };
        const overlap = maskIou(mask(got), mask(want));
        // NaN: neither side sets a cell in the reference's box.
        if (!Number.isNaN(overlap)) errors.overlaps.push(overlap);
      }
    }
  }
}

interface Yolo26Run<Runner extends { dispose(): void }, F extends Found> {
  readonly manifests: readonly ParityManifest[];
  /** The task's runner on the weights at `modelPath`. */
  create(config: ModelConfig, modelPath: ModelPath): Promise<Runner>;
  /** What the runner finds in an image, from CONFIDENCE up. */
  find(runner: Runner, image: ImageBuffer): Promise<F[]>;
  /** The task's own comparison of the paired boxes. */
  compare?(pairs: readonly Pair<F>[]): Measured;
  /** The weight the broken model has back to front. */
  readonly broken: string;
}

/** The parity tests of one task, a family per manifest. */
export async function runYolo26<Runner extends { dispose(): void }, F extends Found>({
  manifests,
  create,
  find,
  compare,
  broken,
}: Yolo26Run<Runner, F>): Promise<void> {
  for (const manifest of manifests) {
    const { family } = manifest;
    const inputs = await readJson<{ images: string[] }>(`${family}/inputs.json`);
    const { detections, letterbox } = await readJson<{
      detections: Wanted[][];
      letterbox?: Placed[];
    }>(`${family}/outputs.json`);
    const images = await Promise.all(inputs.images.map(readImage));
    const reference = await readTensors(`${family}/reference.safetensors`);
    const want = new Map(
      [...reference].map(([name, tensor]) => [name, rows(tensor, images.length)]),
    );

    const measure = async (
      { model, runner }: Loaded<Detector, Runner>,
      margins: Readonly<Record<string, number>>,
    ): Promise<Measured> => {
      const pixels = await pixelsOf(images.length, model.inputSize);
      const distances = new Map<string, number[]>([...want.keys()].map((name) => [name, []]));
      const head: HeadErrors = {
        boxes: [],
        edges: [],
        scores: [],
        kept: 0,
        changed: 0,
        nearTies: 0,
        poses: [],
        positions: [],
        visibilities: [],
        unseen: 0,
        overlaps: [],
      };
      const pairs: Pair<F>[] = [];
      let boxes = 0;
      let missed = 0;
      let nearTies = 0;

      for (const [i, image] of images.entries()) {
        const output = await model.run(pixels[i]!);
        const got = raw(output, model.numClasses);
        const here = Object.fromEntries([...want].map(([name, perImage]) => [name, perImage[i]!]));
        for (const [name, values] of distances) {
          values.push(1 - cosine(got[name]!, here[name]!));
        }
        compareHead(head, got, here, output, model.numClasses, model.inputSize, margins.score!);

        const found = await find(runner, image);
        // Best first: a box pairs with the best reference box it overlaps.
        const wanted = [...detections[i]!].sort((a, b) => b.score - a.score);
        const kept = wanted.filter(({ score }) => score >= CONFIDENCE).length;
        const matches = matchBoxes(
          found,
          wanted.map(({ box: [xmin, ymin, xmax, ymax], classId }) => ({
            xmin,
            ymin,
            xmax,
            ymax,
            classId,
          })),
          IOU,
        );
        boxes += found.length + kept;
        missed += matches.unmatchedGot.length;
        const nearTie = ({ score }: Wanted) => Math.abs(score - CONFIDENCE) < margins.score!;
        for (const [g, w] of matches.pairs) {
          // A box the reference scores under CONFIDENCE is not in its
          // results: a miss, or a near-tie.
          if (w < kept) {
            pairs.push({
              got: found[g]!,
              want: wanted[w]!,
              image,
              placed: letterbox?.[i],
              protos: here.protos,
            });
          } else if (nearTie(wanted[w]!)) nearTies++;
          else missed++;
        }
        for (const w of matches.unmatchedWant) {
          if (w >= kept) continue;
          // A box of the same class over it that is left without a pair
          // was found and is too far: a miss at any score.
          const [xmin, ymin, xmax, ymax] = wanted[w]!.box;
          const tooFar = matches.unmatchedGot.some(
            (g) =>
              found[g]!.classId === wanted[w]!.classId &&
              iou(found[g]!, { xmin, ymin, xmax, ymax }) > 0,
          );
          if (nearTie(wanted[w]!) && !tooFar) nearTies++;
          else missed++;
        }
      }

      const cosines = [...distances].map(([name, values]) => [name, summarize(values)] as const);
      if (compare && pairs.length === 0) {
        throw new Error(`${family}: no box pairs with the reference's, nothing to compare`);
      }
      const task = compare?.(pairs);
      return {
        cells: {
          'anchors the reference keeps': `${head.boxes.length}`,
          'box IoU of an anchor (mean / min)': leastCell(head.boxes),
          [`anchors with a box under IoU ${IOU}`]: underCell(head.boxes, IOU),
          'classes of an anchor kept, both sides': `${head.kept}`,
          'of those only one side keeps': `${head.changed}`,
          'of those only one side keeps, near-ties': `${head.nearTies}`,
          'not gated: box edge error in cells (mean / p99 / max)': cell(head.edges),
          'not gated: score error (mean / p99 / max)': cell(head.scores),
          ...(want.has('keypoints')
            ? {
                'OKS of an anchor (mean / min)': leastCell(head.poses),
                [`anchors with keypoints under OKS ${OKS}`]: underCell(head.poses, OKS),
                'not gated: keypoints only one side sees': `${head.unseen} of ${head.visibilities.length}`,
                'not gated: keypoint error in cells (mean / p99 / max)': cell(head.positions),
                'not gated: visibility error (mean / p99 / max)': cell(head.visibilities),
              }
            : {}),
          ...(want.has('protos')
            ? {
                'IoU of a mask from the head (mean / min)': leastCell(head.overlaps),
                [`masks from the head under IoU ${IOU}`]: underCell(head.overlaps, IOU),
              }
            : {}),
          ...Object.fromEntries(
            cosines.map(([name, summary]) => [
              `not gated: 1 − cos of ${name} over every anchor (mean / p99 / max)`,
              summaryCell(summary),
            ]),
          ),
          'boxes of both sides': `${boxes}`,
          'boxes without a pair': `${missed}`,
          'near-ties, not gated': `${nearTies}`,
          'not gated: score error of a pair (mean / p99 / max)': cell(
            pairs.map(({ got, want: { score } }) => Math.abs(got.score - score)),
          ),
          ...task?.cells,
        },
        metrics: {
          headBoxesMissed: under(head.boxes, IOU),
          detectionsChanged: head.changed / (head.kept - head.nearTies),
          ...(want.has('keypoints') ? { headPosesMissed: under(head.poses, OKS) } : {}),
          ...(want.has('protos') ? { headMasksMissed: under(head.overlaps, IOU) } : {}),
          boxesMissed: missed / (boxes - nearTies),
          ...task?.metrics,
        },
      };
    };

    await runParity({
      manifest,
      load: (config, modelPath) =>
        loadBoth(
          async () => createDetector(await openWeights(modelPath)),
          () => create(config, modelPath),
        ),
      measure,
      broken: {
        label: `${broken} reversed`,
        weights: (modelPath) => reversedWeights(modelPath, broken),
      },
    });
  }
}
