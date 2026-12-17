/** The CPU side of MediaPipe Hands: the palm detector's levels, the rotated
 *  square a hand is cropped from, the way back from a crop to the image, and
 *  which hands are one hand found twice. The constants are those of
 *  MediaPipe's hand landmarker graph. */

import { overlap, type CenterBox, type SsdDetection, type SsdLevel } from '../shared/ssd.ts';
import type { Point } from '../tasks/cv/ops/point.ts';

/** Width and height of the palm detector's input, in pixels. */
export const PALM_INPUT_SIZE = 192;

/** Width and height of the landmark model's input, in pixels. */
export const HAND_INPUT_SIZE = 224;

/** The palm detector's two output levels: the stride of each, in input
 *  pixels, and how many anchors sit on each of its cells. */
export const PALM_LEVELS = [
  { stride: 8, anchorsPerCell: 2 },
  { stride: 16, anchorsPerCell: 6 },
] as const satisfies readonly SsdLevel[];

/** Keypoints the palm detector gives for a palm. */
export const PALM_KEYPOINTS = 7;

/** Values per anchor: a box as centre x, centre y, width, height, then the
 *  palm's keypoints as x, y. */
export const PALM_VALUES = 4 + 2 * PALM_KEYPOINTS;

/** MediaPipe divides the landmark model's z by this, on top of the crop's
 *  width (`normalize_z` of its hand landmarks graph). */
export const LANDMARK_DEPTH_SCALE = 0.4;

/** A palm whose square overlaps one before it by more than this share,
 *  intersection over union, is that hand: the default of MediaPipe's
 *  `min_tracking_confidence`, which its HandAssociationCalculator compares
 *  the overlap with. */
const SAME_HAND_OVERLAP = 0.5;

/** Two followed hands are one hand when at least DUPLICATE_LANDMARKS of
 *  their landmarks lie closer than DUPLICATE_DISTANCE of the larger hand's
 *  palm, and the boxes around their landmarks overlap by more than
 *  DUPLICATE_OVERLAP, intersection over union. The numbers of MediaPipe's
 *  HandLandmarksDeduplicationCalculator. */
const DUPLICATE_LANDMARKS = 10;
const DUPLICATE_DISTANCE = 0.2;
const DUPLICATE_OVERLAP = 0.2;

/** The palm keypoints the hand's direction runs through: the wrist and the
 *  base of the middle finger. */
const WRIST = 0;
const MIDDLE_FINGER_BASE = 2;

/** From a palm to the square around the whole hand: the square is the
 *  palm's longer side times this, moved this share of the palm's height
 *  towards the fingers. */
const PALM_REGION = { scale: 2.6, shift: -0.5 };

/** The same from the landmarks of the frame before. */
const TRACKED_REGION = { scale: 2, shift: -0.1 };

/** The 21 hand landmarks, in the model's order. */
export const HAND_LANDMARKS = [
  'wrist',
  'thumbCmc',
  'thumbMcp',
  'thumbIp',
  'thumbTip',
  'indexMcp',
  'indexPip',
  'indexDip',
  'indexTip',
  'middleMcp',
  'middlePip',
  'middleDip',
  'middleTip',
  'ringMcp',
  'ringPip',
  'ringDip',
  'ringTip',
  'pinkyMcp',
  'pinkyPip',
  'pinkyDip',
  'pinkyTip',
] as const;
export type HandLandmark = (typeof HAND_LANDMARKS)[number];

/** Pairs of landmark indices to draw as bones. */
export const HAND_SKELETON: readonly (readonly [number, number])[] = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [13, 17],
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
];

/** The landmarks that stay put when fingers bend: the wrist, the thumb's
 *  base and the two lower joints of each finger. The tracked region is
 *  fitted around them. */
const STABLE_LANDMARKS = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18] as const;
const INDEX_BASE = 5;
const MIDDLE_BASE = 9;
const RING_BASE = 13;
const PINKY_BASE = 17;

/** One palm with its 7 keypoints, in image pixels. */
export type Palm = SsdDetection;

/** A square of the image, turned: its centre and side in image pixels, and
 *  its turn in radians, clockwise on screen, 0 for fingers pointing up. */
export interface HandRegion {
  readonly xCenter: number;
  readonly yCenter: number;
  readonly size: number;
  readonly rotation: number;
}

/** The turn that puts `to` straight above `from` on screen, in radians
 *  between -π and π. Straight above is π / 2, which differs from MediaPipe's
 *  Tasks graph on purpose: that graph passes 90 to a field read as radians,
 *  so its square for a palm is turned 90 − π / 2 radians further, 26.6°
 *  less whole turns. It matters on the frame a hand is found only: the
 *  square after it comes from the landmarks. */
function rotationOf(from: Point, to: Point): number {
  const rotation = Math.PI / 2 - Math.atan2(-(to.y - from.y), to.x - from.x);
  return rotation - 2 * Math.PI * Math.floor((rotation + Math.PI) / (2 * Math.PI));
}

/** A box with a turn, grown into the square the landmark model reads. */
function regionAround(
  box: { xCenter: number; yCenter: number; width: number; height: number },
  rotation: number,
  { scale, shift }: { scale: number; shift: number },
): HandRegion {
  return {
    xCenter: box.xCenter - box.height * shift * Math.sin(rotation),
    yCenter: box.yCenter + box.height * shift * Math.cos(rotation),
    size: Math.max(box.width, box.height) * scale,
    rotation,
  };
}

/** The square around the hand of `palm`, a palm in image pixels. */
export function regionFromPalm(palm: Palm): HandRegion {
  const rotation = rotationOf(palm.keypoints[WRIST]!, palm.keypoints[MIDDLE_FINGER_BASE]!);
  return regionAround(palm, rotation, PALM_REGION);
}

/** The square to look for a hand in next, from its 21 `landmarks` in image
 *  pixels. */
export function regionFromLandmarks(landmarks: readonly Point[]): HandRegion {
  const index = landmarks[INDEX_BASE]!;
  const middle = landmarks[MIDDLE_BASE]!;
  const ring = landmarks[RING_BASE]!;
  const rotation = rotationOf(landmarks[0]!, {
    x: ((index.x + ring.x) / 2 + middle.x) / 2,
    y: ((index.y + ring.y) / 2 + middle.y) / 2,
  });
  const stable = STABLE_LANDMARKS.map((landmark) => landmarks[landmark]!);
  const bounds = (value: (point: Point) => number) => {
    const values = stable.map(value);
    return { low: Math.min(...values), high: Math.max(...values) };
  };
  const x = bounds((point) => point.x);
  const y = bounds((point) => point.y);
  const middleX = (x.low + x.high) / 2;
  const middleY = (y.low + y.high) / 2;
  // The box around the landmarks with the hand turned upright
  const cos = Math.cos(rotation);
  const sin = Math.sin(rotation);
  const across = bounds((point) => (point.x - middleX) * cos + (point.y - middleY) * sin);
  const along = bounds((point) => -(point.x - middleX) * sin + (point.y - middleY) * cos);
  const acrossMiddle = (across.low + across.high) / 2;
  const alongMiddle = (along.low + along.high) / 2;
  return regionAround(
    {
      xCenter: middleX + acrossMiddle * cos - alongMiddle * sin,
      yCenter: middleY + acrossMiddle * sin + alongMiddle * cos,
      width: across.high - across.low,
      height: along.high - along.low,
    },
    rotation,
    TRACKED_REGION,
  );
}

/** The regions to read next: `followed`, then each of the first `maxHands`
 *  of `found` that overlaps none of the regions before it by more than
 *  SAME_HAND_OVERLAP, at most `maxHands` in all. MediaPipe cuts the
 *  detector's list to `num_hands` before this and the result after. The
 *  overlap is of the squares upright: like MediaPipe, it leaves their turn
 *  out. */
export function withNewHands(
  followed: readonly HandRegion[],
  found: readonly HandRegion[],
  maxHands: number,
): HandRegion[] {
  const upright = ({ xCenter, yCenter, size }: HandRegion): CenterBox => ({
    xCenter,
    yCenter,
    width: size,
    height: size,
  });
  const regions = [...followed];
  for (const region of found.slice(0, maxHands)) {
    const known = regions.some(
      (other) => overlap(upright(other), upright(region)) > SAME_HAND_OVERLAP,
    );
    if (!known) regions.push(region);
  }
  return regions.slice(0, maxHands);
}

/** The indices of the hands that repeat a hand before them in `hands`,
 *  each the 21 landmarks of one hand in image pixels. */
export function duplicateHands(hands: readonly (readonly Point[])[]): number[] {
  const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);
  /** The longest side of the triangle of the wrist and the bases of the
   *  index and little fingers: the size of the palm. */
  const palmSizes = hands.map((hand) => {
    const wrist = hand[0]!;
    const index = hand[INDEX_BASE]!;
    const pinky = hand[PINKY_BASE]!;
    return Math.max(distance(wrist, index), distance(index, pinky), distance(pinky, wrist));
  });
  const boxes = hands.map((hand): CenterBox => {
    const xs = hand.map((point) => point.x);
    const ys = hand.map((point) => point.y);
    const [left, right] = [Math.min(...xs), Math.max(...xs)];
    const [top, bottom] = [Math.min(...ys), Math.max(...ys)];
    return {
      xCenter: (left + right) / 2,
      yCenter: (top + bottom) / 2,
      width: right - left,
      height: bottom - top,
    };
  });
  const kept: number[] = [];
  const duplicates: number[] = [];
  hands.forEach((hand, i) => {
    const repeats = kept.some((other) => {
      const near = DUPLICATE_DISTANCE * Math.max(palmSizes[i]!, palmSizes[other]!);
      const close = hand.filter((point, at) => distance(point, hands[other]![at]!) < near);
      return (
        close.length >= DUPLICATE_LANDMARKS && overlap(boxes[i]!, boxes[other]!) > DUPLICATE_OVERLAP
      );
    });
    (repeats ? duplicates : kept).push(i);
  });
  return duplicates;
}

/** A world landmark's x and y as the image sees them: the landmark model
 *  gives them along the axes of its crop, which is turned by `rotation`. */
export function worldToImageAxes(x: number, y: number, rotation: number): Point {
  const cos = Math.cos(rotation);
  const sin = Math.sin(rotation);
  return { x: x * cos - y * sin, y: x * sin + y * cos };
}

/** A point of the crop of `region`, 0 to 1 across it, in image pixels. The
 *  crop samples the image at the centres of its pixels, as MediaPipe's GPU
 *  path does, so 0 and 1 are the square's edges. */
export function regionToImage(region: HandRegion, x: number, y: number): Point {
  const cos = Math.cos(region.rotation);
  const sin = Math.sin(region.rotation);
  const across = (x - 0.5) * region.size;
  const along = (y - 0.5) * region.size;
  return {
    x: region.xCenter + across * cos - along * sin,
    y: region.yCenter + across * sin + along * cos,
  };
}
