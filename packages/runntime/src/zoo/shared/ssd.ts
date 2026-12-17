/** The CPU side of MediaPipe's SSD detectors, the palm detector and
 *  BlazeFace: the anchors, the decoding of boxes and keypoints, the weighted
 *  merge of overlapping detections, and the way from the detector's square
 *  input back to the image. */

import type { Point } from '../tasks/cv/ops/point.ts';

/** One output level of a detector: its stride, in input pixels, and how
 *  many anchors sit on each of its cells. */
export interface SsdLevel {
  readonly stride: number;
  readonly anchorsPerCell: number;
}

/** One detection, its box and keypoints in pixels: of the detector's input
 *  as decodeDetections gives it, of the image after detectionToImage. */
export interface SsdDetection {
  /** The score, 0 to 1. */
  readonly score: number;
  readonly xCenter: number;
  readonly yCenter: number;
  readonly width: number;
  readonly height: number;
  readonly keypoints: readonly Point[];
}

/** An upright box, by its centre. */
export interface CenterBox {
  readonly xCenter: number;
  readonly yCenter: number;
  readonly width: number;
  readonly height: number;
}

/** Raw scores are cut to this range before the sigmoid. */
const SCORE_LIMIT = 100;

/** Detections that overlap by more than this share, intersection over
 *  union, are one detection. */
const MERGE_OVERLAP = 0.3;

/** Values a box takes before the keypoints: centre x, centre y, width,
 *  height. */
const BOX_VALUES = 4;

/** The anchor centres, x then y per anchor, in pixels of a detector's
 *  square input `inputSize` wide, in the order the model writes its
 *  anchors: level by level, row by row. Every anchor has the size of the
 *  whole input. */
export function ssdAnchors(inputSize: number, levels: readonly SsdLevel[]): Float32Array {
  const centers: number[] = [];
  for (const { stride, anchorsPerCell } of levels) {
    const cells = inputSize / stride;
    for (let row = 0; row < cells; row++) {
      for (let column = 0; column < cells; column++) {
        for (let anchor = 0; anchor < anchorsPerCell; anchor++) {
          centers.push((column + 0.5) * stride, (row + 0.5) * stride);
        }
      }
    }
  }
  return new Float32Array(centers);
}

/** How many f32 values each output of a detector holds, per level its
 *  scores, then its boxes with `values` per anchor. */
export function ssdOutputSizes(
  inputSize: number,
  levels: readonly SsdLevel[],
  values: number,
): number[] {
  return levels.flatMap(({ stride, anchorsPerCell }) => {
    const cells = (inputSize / stride) ** 2;
    return [anchorsPerCell * cells, anchorsPerCell * values * cells];
  });
}

/** A detector's outputs as decodeDetections reads them: a cell's anchors
 *  together, `values` per anchor. `outputs` holds them as the model gives
 *  them, in the order of ssdOutputSizes, each one plane per anchor and
 *  value, `[anchors · values, cells, cells]`. */
export function ssdOutputsByAnchor(
  outputs: Float32Array,
  inputSize: number,
  levels: readonly SsdLevel[],
  values: number,
): { scores: Float32Array; boxes: Float32Array } {
  const anchors = levels.reduce(
    (sum, { stride, anchorsPerCell }) => sum + anchorsPerCell * (inputSize / stride) ** 2,
    0,
  );
  const scores = new Float32Array(anchors);
  const boxes = new Float32Array(anchors * values);
  let at = 0;
  let anchor = 0;
  for (const { stride, anchorsPerCell } of levels) {
    const cells = (inputSize / stride) ** 2;
    const scoresAt = at;
    const boxesAt = at + anchorsPerCell * cells;
    at = boxesAt + anchorsPerCell * values * cells;
    for (let cell = 0; cell < cells; cell++) {
      for (let inCell = 0; inCell < anchorsPerCell; inCell++, anchor++) {
        scores[anchor] = outputs[scoresAt + inCell * cells + cell]!;
        for (let value = 0; value < values; value++) {
          boxes[anchor * values + value] =
            outputs[boxesAt + (inCell * values + value) * cells + cell]!;
        }
      }
    }
  }
  return { scores, boxes };
}

/** The detections scored `scoreThreshold` or more, best first, with
 *  overlapping ones merged. `scores` holds one raw score per anchor and
 *  `boxes` as many values for each: a box as centre x, centre y, width,
 *  height, then the keypoints as x, y, both in `anchors` order. An anchor
 *  whose score or box holds a value that is not a finite number is no
 *  detection. */
export function decodeDetections(
  boxes: Float32Array,
  scores: Float32Array,
  anchors: Float32Array,
  scoreThreshold: number,
): SsdDetection[] {
  const values = boxes.length / scores.length;
  const found: SsdDetection[] = [];
  for (let anchor = 0; anchor < scores.length; anchor++) {
    const raw = Math.min(Math.max(scores[anchor]!, -SCORE_LIMIT), SCORE_LIMIT);
    const score = 1 / (1 + Math.exp(-raw));
    // Not `score < scoreThreshold`: that keeps a NaN.
    if (!(score >= scoreThreshold)) continue;
    const at = anchor * values;
    if (!boxes.subarray(at, at + values).every(Number.isFinite)) continue;
    const x = anchors[anchor * 2]!;
    const y = anchors[anchor * 2 + 1]!;
    found.push({
      score,
      xCenter: boxes[at]! + x,
      yCenter: boxes[at + 1]! + y,
      width: boxes[at + 2]!,
      height: boxes[at + 3]!,
      keypoints: Array.from({ length: (values - BOX_VALUES) / 2 }, (_, keypoint) => ({
        x: boxes[at + BOX_VALUES + keypoint * 2]! + x,
        y: boxes[at + BOX_VALUES + 1 + keypoint * 2]! + y,
      })),
    });
  }
  return mergeDetections(found);
}

/** Intersection over union of two boxes. */
export function overlap(a: CenterBox, b: CenterBox): number {
  const width =
    Math.min(a.xCenter + a.width / 2, b.xCenter + b.width / 2) -
    Math.max(a.xCenter - a.width / 2, b.xCenter - b.width / 2);
  const height =
    Math.min(a.yCenter + a.height / 2, b.yCenter + b.height / 2) -
    Math.max(a.yCenter - a.height / 2, b.yCenter - b.height / 2);
  if (width <= 0 || height <= 0) return 0;
  const shared = width * height;
  return shared / (a.width * a.height + b.width * b.height - shared);
}

/** Merges detections that overlap, as MediaPipe's weighted non-maximum
 *  suppression does: each group becomes one detection with the best score
 *  of the group, and the box and keypoints averaged by score. Best first. A
 *  box without an area overlaps nothing, itself included: as in MediaPipe,
 *  the best detection left is then kept as it is and the merge ends there,
 *  without the detections after it. */
export function mergeDetections(detections: readonly SsdDetection[]): SsdDetection[] {
  let left = [...detections].sort((a, b) => b.score - a.score);
  const merged: SsdDetection[] = [];
  while (left.length > 0) {
    const best = left[0]!;
    const group = left.filter((detection) => overlap(best, detection) > MERGE_OVERLAP);
    if (group.length === 0) {
      merged.push(best);
      break;
    }
    left = left.filter((detection) => !group.includes(detection));
    const total = group.reduce((sum, detection) => sum + detection.score, 0);
    const average = (value: (detection: SsdDetection) => number) =>
      group.reduce((sum, detection) => sum + value(detection) * detection.score, 0) / total;
    merged.push({
      score: best.score,
      xCenter: average((detection) => detection.xCenter),
      yCenter: average((detection) => detection.yCenter),
      width: average((detection) => detection.width),
      height: average((detection) => detection.height),
      keypoints: best.keypoints.map((_, keypoint) => ({
        x: average((detection) => detection.keypoints[keypoint]!.x),
        y: average((detection) => detection.keypoints[keypoint]!.y),
      })),
    });
  }
  return merged;
}

/** `detection`, in pixels of a detector's square input `inputSize` wide,
 *  in pixels of the image the input was read from: the input is the
 *  smallest upright square around the whole image, `[width, height]`. */
export function detectionToImage(
  detection: SsdDetection,
  inputSize: number,
  [width, height]: readonly [number, number],
): SsdDetection {
  const scale = Math.max(width, height) / inputSize;
  const toImage = ({ x, y }: Point) => ({
    x: (x - inputSize / 2) * scale + width / 2,
    y: (y - inputSize / 2) * scale + height / 2,
  });
  const center = toImage({ x: detection.xCenter, y: detection.yCenter });
  return {
    score: detection.score,
    xCenter: center.x,
    yCenter: center.y,
    width: detection.width * scale,
    height: detection.height * scale,
    keypoints: detection.keypoints.map(toImage),
  };
}
