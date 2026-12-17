/** The CPU side of MediaPipe's face landmarker around its landmark model:
 *  the turned square a face is cropped from, the way back from a crop to
 *  the image, and which squares to read in the next frame. The constants
 *  are those of MediaPipe's face landmarker graph. */

import type { ImageRegion } from '../../core/internal.ts';
import { regionToImage } from '../hands/pipeline.ts';
import type { Point } from '../tasks/cv/ops/point.ts';

/** Width and height of the landmark model's input, in pixels. */
export const FACE_INPUT_SIZE = 256;

/** Landmarks the model gives for a face: the 468 of the face mesh, then 5
 *  around each iris. */
export const FACE_LANDMARK_COUNT = 478;

/** From the box of a face to the square the landmark model reads: the box's
 *  longer side times this. The box is a detector's, or the one around the
 *  landmarks of the frame before. */
const REGION_SCALE = 1.5;

/** A square that overlaps another by more than this share, intersection
 *  over union, holds the same face: the default of MediaPipe's
 *  `min_tracking_confidence`, which its AssociationNormRectCalculator
 *  compares the overlap with. */
const SAME_FACE_OVERLAP = 0.5;

/** The landmarks a face's turn is read from: the outer corners of the eyes,
 *  the eye on the left of the picture of an upright face first. */
const EYE_CORNERS = [33, 263] as const;

/** A face as a detector gives it, in image pixels. */
export interface FaceDetection {
  readonly xCenter: number;
  readonly yCenter: number;
  readonly width: number;
  readonly height: number;
  /** The face's keypoints. The first two are the eyes, the eye on the left
   *  of the picture of an upright face first, as BlazeFace orders them. */
  readonly keypoints: readonly Point[];
}

/** One landmark of a face: `x` and `y` in image pixels, `z` its depth from
 *  the middle of the head, smaller towards the camera, on the scale of
 *  `x`. */
export interface FacePoint extends Point {
  readonly z: number;
}

/** The turn that puts `to` level with `from` and right of it on screen, in
 *  radians, clockwise on screen. */
const rotationOf = (from: Point, to: Point) => Math.atan2(to.y - from.y, to.x - from.x);

/** The square around the face of `detection`, its eyes level. MediaPipe
 *  takes 1.5 times the box's width and height and stretches that
 *  rectangle into the model's input. This is the square around its longer
 *  side: the same when the box is square. It matters on the frame a face
 *  is found only: the square after it comes from the landmarks. */
export function regionFromDetection(detection: FaceDetection): ImageRegion {
  return {
    xCenter: detection.xCenter,
    yCenter: detection.yCenter,
    size: Math.max(detection.width, detection.height) * REGION_SCALE,
    rotation: rotationOf(detection.keypoints[0]!, detection.keypoints[1]!),
  };
}

/** The square to look for a face in next, from its `landmarks` in image
 *  pixels: around the upright box of them all, the eyes level. */
export function regionFromLandmarks(landmarks: readonly Point[]): ImageRegion {
  const bounds = (value: (point: Point) => number) => {
    const values = landmarks.map(value);
    return { low: Math.min(...values), high: Math.max(...values) };
  };
  const x = bounds((point) => point.x);
  const y = bounds((point) => point.y);
  return {
    xCenter: (x.low + x.high) / 2,
    yCenter: (y.low + y.high) / 2,
    size: Math.max(x.high - x.low, y.high - y.low) * REGION_SCALE,
    rotation: rotationOf(landmarks[EYE_CORNERS[0]]!, landmarks[EYE_CORNERS[1]]!),
  };
}

/** Intersection over union of two squares, both taken upright: like
 *  MediaPipe, it leaves their turn out. */
function overlap(a: ImageRegion, b: ImageRegion): number {
  const shared = (aCenter: number, bCenter: number) =>
    Math.min(aCenter + a.size / 2, bCenter + b.size / 2) -
    Math.max(aCenter - a.size / 2, bCenter - b.size / 2);
  const width = shared(a.xCenter, b.xCenter);
  const height = shared(a.yCenter, b.yCenter);
  if (width <= 0 || height <= 0) return 0;
  const area = width * height;
  return area / (a.size ** 2 + b.size ** 2 - area);
}

/** The regions to read next: `followed`, then the first `maxFaces` of
 *  `found`, at most `maxFaces` in all. A region takes the place of every
 *  region before it that it overlaps by more than SAME_FACE_OVERLAP, so a
 *  face a detector finds again is read where the detector found it, and
 *  two followed regions that drift onto one face become one. */
export function withFoundFaces(
  followed: readonly ImageRegion[],
  found: readonly ImageRegion[],
  maxFaces: number,
): ImageRegion[] {
  let regions: ImageRegion[] = [];
  for (const region of [...followed, ...found.slice(0, maxFaces)]) {
    regions = regions.filter((other) => overlap(other, region) <= SAME_FACE_OVERLAP);
    regions.push(region);
  }
  return regions.slice(0, maxFaces);
}

/** The landmarks of the crop of `region` in image pixels. `values` holds x,
 *  y and z per landmark, each over the crop's side: x and y from 0 to 1
 *  across it. */
export function landmarksToImage(region: ImageRegion, values: Float32Array): FacePoint[] {
  return Array.from({ length: values.length / 3 }, (_, landmark) => ({
    ...regionToImage(region, values[landmark * 3]!, values[landmark * 3 + 1]!),
    z: values[landmark * 3 + 2]! * region.size,
  }));
}
