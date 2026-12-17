import { describe, expect, it } from 'vitest';
import type { ImageRegion } from '../../../src/core/internal.ts';
import {
  FACE_LANDMARK_COUNT,
  landmarksToImage,
  regionFromDetection,
  regionFromLandmarks,
  withFoundFaces,
} from '../../../src/zoo/face-landmarker/pipeline.ts';
import type { SsdDetection } from '../../../src/zoo/shared/ssd.ts';
import type { Point } from '../../../src/zoo/tasks/cv/ops/point.ts';

/** A detection with a box around (100, 80) and the given eyes. */
const detection = (width: number, height: number, eyes: readonly [Point, Point]): SsdDetection => ({
  score: 0.9,
  xCenter: 100,
  yCenter: 80,
  width,
  height,
  keypoints: eyes,
});

/** 478 landmarks on (90, 50), but for the ones given by index. */
const landmarks = (placed: Readonly<Record<number, Point>>): Point[] =>
  Array.from({ length: FACE_LANDMARK_COUNT }, (_, i) => placed[i] ?? { x: 90, y: 50 });

/** An upright square. */
const square = (xCenter: number, yCenter: number, size: number, rotation = 0): ImageRegion => ({
  xCenter,
  yCenter,
  size,
  rotation,
});

describe('regionFromDetection', () => {
  it.each([
    ['a wide box', 60, 40, 90],
    ['a tall box', 40, 60, 90],
    ['a square box', 50, 50, 75],
  ])('takes 1.5 times the longer side of %s, on its centre', (_name, width, height, size) => {
    const eyes = [
      { x: 90, y: 70 },
      { x: 110, y: 70 },
    ] as const;
    expect(regionFromDetection(detection(width, height, eyes))).toEqual({
      xCenter: 100,
      yCenter: 80,
      size,
      rotation: 0,
    });
  });

  it.each([
    // y grows down the screen, so the second eye below the first is a turn
    // clockwise.
    ['level', { x: 110, y: 70 }, 0],
    ['an eighth clockwise', { x: 110, y: 90 }, Math.PI / 4],
    ['a quarter clockwise', { x: 90, y: 90 }, Math.PI / 2],
    ['an eighth anticlockwise', { x: 110, y: 50 }, -Math.PI / 4],
    ['a quarter anticlockwise', { x: 90, y: 50 }, -Math.PI / 2],
  ])('turns the square with eyes %s', (_name, second, rotation) => {
    const region = regionFromDetection(detection(40, 40, [{ x: 90, y: 70 }, second]));
    expect(region.rotation).toBeCloseTo(rotation, 12);
  });

  it('turns the square half a turn for a face upside down', () => {
    const eyes = [
      { x: 110, y: 70 },
      { x: 90, y: 70 },
    ] as const;
    // π and −π are the same turn.
    expect(Math.abs(regionFromDetection(detection(40, 40, eyes)).rotation)).toBeCloseTo(
      Math.PI,
      12,
    );
  });

  it('gives a crop whose rows run along the line of the eyes', () => {
    const eyes = [
      { x: 80, y: 60 },
      { x: 110, y: 100 },
    ] as const;
    const region = regionFromDetection(detection(40, 40, eyes));
    // The crop's left and right edges, at mid height, in the image.
    const [left, right] = landmarksToImage(region, Float32Array.of(0, 0.5, 0, 1, 0.5, 0));
    // The eyes are 30 right and 40 down of each other, 50 apart, and the
    // square is 60 wide.
    expect(right!.x - left!.x).toBeCloseTo((60 * 30) / 50, 10);
    expect(right!.y - left!.y).toBeCloseTo((60 * 40) / 50, 10);
  });
});

describe('regionFromLandmarks', () => {
  /** Landmarks from 40 to 140 across and from 20 to 80 down. */
  const corners = { 0: { x: 40, y: 20 }, 477: { x: 140, y: 80 } };

  it('takes 1.5 times the longer side of the box around every landmark', () => {
    // The box is 100 by 60 around (90, 50). Both eye corners are on (90, 50).
    const region = regionFromLandmarks(landmarks({ ...corners, 263: { x: 100, y: 50 } }));
    expect(region).toEqual({ xCenter: 90, yCenter: 50, size: 150, rotation: 0 });
  });

  it('counts the iris landmarks, the last 10, in the box', () => {
    const region = regionFromLandmarks(
      landmarks({ 468: { x: 290, y: 50 }, 263: { x: 91, y: 50 } }),
    );
    // From 90 to 290 across, and no height.
    expect(region).toEqual({ xCenter: 190, yCenter: 50, size: 300, rotation: 0 });
  });

  it.each([
    ['level', { x: 60, y: 40 }, { x: 100, y: 40 }, 0],
    ['an eighth clockwise', { x: 60, y: 40 }, { x: 100, y: 80 }, Math.PI / 4],
    ['a quarter anticlockwise', { x: 60, y: 80 }, { x: 60, y: 40 }, -Math.PI / 2],
  ])('reads the turn from eye corners 33 and 263, %s', (_name, first, second, rotation) => {
    const region = regionFromLandmarks(landmarks({ ...corners, 33: first, 263: second }));
    expect(region.rotation).toBeCloseTo(rotation, 12);
    // The box is upright whatever the turn.
    expect(region).toMatchObject({ xCenter: 90, yCenter: 50, size: 150 });
  });
});

describe('landmarksToImage', () => {
  it.each([
    // An upright square of 100 pixels around (200, 100).
    ['the top left corner', 0, [0, 0], [150, 50]],
    ['the middle', 0, [0.5, 0.5], [200, 100]],
    ['the bottom right corner', 0, [1, 1], [250, 150]],
    // Turned a quarter clockwise, the crop's right is the image's bottom
    // and the crop's bottom the image's left.
    ['the right edge, turned a quarter', Math.PI / 2, [1, 0.5], [200, 150]],
    ['the bottom edge, turned a quarter', Math.PI / 2, [0.5, 1], [150, 100]],
    // Turned half a turn, the corners swap.
    ['the top left corner, turned half', Math.PI, [0, 0], [250, 150]],
  ])('puts %s of the crop on the image', (_name, rotation, [x, y], [imageX, imageY]) => {
    const [point] = landmarksToImage(square(200, 100, 100, rotation), Float32Array.of(x!, y!, 0));
    expect(point!.x).toBeCloseTo(imageX!, 10);
    expect(point!.y).toBeCloseTo(imageY!, 10);
  });

  it('scales z as x: by the side of the square, whatever its turn', () => {
    const values = Float32Array.of(0.5, 0.5, 0.25, 0.5, 0.5, -0.5);
    const points = landmarksToImage(square(200, 100, 80, 1), values);
    expect(points.map((point) => point.z)).toEqual([20, -40]);
  });

  it('gives one point per 3 values, in their order', () => {
    const values = new Float32Array(3 * FACE_LANDMARK_COUNT);
    values[3 * 477] = 1;
    const points = landmarksToImage(square(50, 50, 100), values);
    expect(points.length).toBe(FACE_LANDMARK_COUNT);
    expect(points[0]).toEqual({ x: 0, y: 0, z: 0 });
    expect(points[477]).toEqual({ x: 100, y: 0, z: 0 });
  });
});

describe('withFoundFaces', () => {
  const A = square(50, 50, 30);
  const B = square(150, 50, 30);
  const C = square(250, 50, 30);
  // Squares of 30 moved 9 apart share 21 · 30 of 2 · 900 − 630: 0.54.
  const NEAR_A = square(59, 50, 30);
  // Moved 12 apart they share 18 · 30 of 1800 − 540: 0.43.
  const BESIDE_A = square(62, 50, 30);
  // Moved 10 apart they share 600 of 1800 − 600: 0.5, which is not over it.
  const HALF_OVER_A = square(60, 50, 30);

  it.each([
    ['keeps the followed regions when nothing is found', [A, B], [], 2, [A, B]],
    ['adds a found face after the followed ones', [A], [B], 2, [A, B]],
    ['takes the found faces in their order', [], [B, A], 2, [B, A]],
    ['reads a followed face where it is found again', [A], [NEAR_A], 2, [NEAR_A]],
    ['moves a face found again behind the other followed ones', [A, B], [NEAR_A], 2, [B, NEAR_A]],
    ['keeps a found face that overlaps a followed one less', [A], [BESIDE_A], 2, [A, BESIDE_A]],
    ['keeps both at an overlap of exactly a half', [A], [HALF_OVER_A], 2, [A, HALF_OVER_A]],
    [
      'makes one of two followed regions on one face, the later',
      [A, NEAR_A, B],
      [],
      3,
      [NEAR_A, B],
    ],
    ['makes one of two found faces on one place, the later', [], [A, NEAR_A], 2, [NEAR_A]],
    [
      'leaves the turn out of the overlap',
      [A],
      [square(50, 50, 30, 1)],
      2,
      [square(50, 50, 30, 1)],
    ],
    ['cuts the found faces off at maxFaces', [A, B], [C], 2, [A, B]],
    ['looks at the first maxFaces found faces only', [], [A, B, C], 2, [A, B]],
    // NEAR_A is found third, past maxFaces, so A keeps its place.
    ['drops nothing for a found face past maxFaces', [A], [B, C, NEAR_A], 2, [A, B]],
  ])('%s', (_name, followed, found, maxFaces, want) => {
    expect(withFoundFaces(followed, found, maxFaces)).toEqual(want);
  });
});
