/** createFaceTracking on a detector and a landmark reader that are stand-ins
 *  with known answers, so the faces it returns and the squares it reads
 *  next follow from arithmetic. */
import { describe, expect, it, vi } from 'vitest';
import type { ImageRegion } from '../../../src/core/internal.ts';
import { FACE_LANDMARK_COUNT } from '../../../src/zoo/face-landmarker/pipeline.ts';
import type { FaceReading } from '../../../src/zoo/face-landmarker/reader.ts';
import { createFaceTracking } from '../../../src/zoo/face-landmarker/tracking.ts';
import type { SsdDetection } from '../../../src/zoo/shared/ssd.ts';

/** No stand-in reads the frame. */
const FRAME = {} as GPUTexture;

/** A face with a box of `box` pixels around (`xCenter`, 80) and level eyes.
 *  Its square is 1.5 times the box, upright. */
const detection = (xCenter: number, box = 40): SsdDetection => ({
  score: 0.9,
  xCenter,
  yCenter: 80,
  width: box,
  height: box,
  keypoints: [
    { x: xCenter - 10, y: 70 },
    { x: xCenter + 10, y: 70 },
  ],
});
const square = (xCenter: number, size: number): ImageRegion => ({
  xCenter,
  yCenter: 80,
  size,
  rotation: 0,
});
/** The square of detection(xCenter). */
const found = (xCenter: number) => square(xCenter, 60);

/** Landmarks, over the crop's side, from a quarter to three quarters of the
 *  crop both ways, with the eye corners level: in a square of 60 pixels a
 *  box of 30 around the square's middle, so the square to read next is 45
 *  pixels around the same middle. Every z is 0.1. */
const LANDMARKS = Float32Array.from({ length: 3 * FACE_LANDMARK_COUNT }, (_, i) => {
  if (i % 3 === 2) return 0.1;
  const landmark = Math.floor(i / 3);
  if (landmark === 0) return 0.25;
  if (landmark === 477) return 0.75;
  if (landmark === 33) return i % 3 === 0 ? 0.25 : 0.5;
  if (landmark === 263) return i % 3 === 0 ? 0.75 : 0.5;
  return 0.5;
});
/** The square to read after found(xCenter). */
const followed = (xCenter: number) => square(xCenter, 45);

/** A detector that finds `faces.found`, and a reader that gives LANDMARKS
 *  with `faces.presence` for every region. */
function standIns() {
  const faces = { found: [] as SsdDetection[], presence: 0.9 };
  const detector = { detect: vi.fn(() => Promise.resolve(faces.found)) };
  const reader = {
    read: vi.fn((_source: GPUTexture | GPUExternalTexture, regions: readonly ImageRegion[]) =>
      Promise.resolve(
        regions.map((): FaceReading => ({ landmarks: LANDMARKS, presence: faces.presence })),
      ),
    ),
    dispose: () => undefined,
  };
  /** The regions of each read() so far. */
  const reads = () => reader.read.mock.calls.map(([, regions]) => regions);
  return { faces, detector, reader, reads };
}

describe('createFaceTracking', () => {
  it('finds a face on one frame and reads its landmarks from the next', async () => {
    const { faces, detector, reader, reads } = standIns();
    faces.found = [detection(100)];
    const tracking = createFaceTracking(detector, reader, 1);
    expect(await tracking.track(FRAME, 0.5)).toEqual([]);

    const [face, ...others] = await tracking.track(FRAME, 0.5);
    expect(others).toEqual([]);
    expect(reads()).toEqual([[], [found(100)]]);
    expect(face!.presence).toBe(0.9);
    expect(face!.landmarks.length).toBe(FACE_LANDMARK_COUNT);
    // The square is 60 pixels around (100, 80): a quarter of the crop is 15
    // pixels left and above its middle, and a z of 0.1 is 6 pixels.
    const z = Math.fround(0.1) * 60;
    expect(face!.landmarks[0]).toEqual({ x: 85, y: 65, z });
    expect(face!.landmarks[1]).toEqual({ x: 100, y: 80, z });
    expect(face!.landmarks[33]).toEqual({ x: 85, y: 80, z });
    expect(face!.landmarks[477]).toEqual({ x: 115, y: 95, z });
  });

  it('reads a followed face in the square around its landmarks', async () => {
    const { faces, detector, reader, reads } = standIns();
    faces.found = [detection(100)];
    const tracking = createFaceTracking(detector, reader, 1);
    for (let frame = 0; frame < 4; frame++) await tracking.track(FRAME, 0.5);
    // In a square of 45 the landmarks' box is 22.5 around the same middle,
    // and the square after it 33.75.
    expect(reads()).toEqual([[], [found(100)], [followed(100)], [square(100, 33.75)]]);
  });

  it('runs the detector only while fewer than maxFaces faces are followed', async () => {
    const { faces, detector, reader } = standIns();
    faces.found = [detection(100)];
    const tracking = createFaceTracking(detector, reader, 2);
    // Frame 1 follows no face, frames 2 and 3 one: the detector finds the
    // same face again each time, which never makes a second.
    for (let frame = 0; frame < 3; frame++) await tracking.track(FRAME, 0.5);
    expect(detector.detect).toHaveBeenCalledTimes(3);

    faces.found = [detection(100), detection(300)];
    await tracking.track(FRAME, 0.5);
    expect(detector.detect).toHaveBeenCalledTimes(4);
    // Two faces are followed from here on.
    expect((await tracking.track(FRAME, 0.5)).length).toBe(2);
    await tracking.track(FRAME, 0.5);
    expect(detector.detect).toHaveBeenCalledTimes(4);
  });

  it('reads a followed face where the detector finds it again', async () => {
    const { faces, detector, reader, reads } = standIns();
    faces.found = [detection(100)];
    const tracking = createFaceTracking(detector, reader, 2);
    await tracking.track(FRAME, 0.5);
    faces.found = [];
    await tracking.track(FRAME, 0.5);
    // The landmarks read in followed(100) give a square of 33.75 around
    // (100, 80), and the detector one of 36 around (102, 80). They share
    // 32.875 · 33.75 of 33.75² + 36² less that: 0.84.
    faces.found = [detection(102, 24)];
    await tracking.track(FRAME, 0.5);
    await tracking.track(FRAME, 0.5);
    expect(reads().slice(2)).toEqual([[followed(100)], [square(102, 36)]]);
  });

  it('follows a face the detector finds beside a followed one', async () => {
    const { faces, detector, reader, reads } = standIns();
    faces.found = [detection(100)];
    const tracking = createFaceTracking(detector, reader, 2);
    await tracking.track(FRAME, 0.5);
    faces.found = [detection(300)];
    await tracking.track(FRAME, 0.5);
    await tracking.track(FRAME, 0.5);
    expect(reads()[2]).toEqual([followed(100), found(300)]);
  });

  it.each([
    ['on the threshold', 0.5, 0.5],
    ['under the threshold', 0.4, 0.5],
    ['that is not a number', NaN, 0.5],
  ])('loses a face with a presence %s', async (_name, presence, threshold) => {
    const { faces, detector, reader, reads } = standIns();
    faces.found = [detection(100)];
    const tracking = createFaceTracking(detector, reader, 1);
    await tracking.track(FRAME, threshold);
    faces.found = [];
    faces.presence = presence;
    expect(await tracking.track(FRAME, threshold)).toEqual([]);
    // The frame after reads nothing, and the detector, which rested while
    // the one face was followed, looks again.
    await tracking.track(FRAME, threshold);
    expect(reads()).toEqual([[], [found(100)], []]);
    expect(detector.detect).toHaveBeenCalledTimes(2);
  });

  it('keeps a face with a presence over the threshold', async () => {
    const { faces, detector, reader } = standIns();
    faces.found = [detection(100)];
    faces.presence = 0.51;
    const tracking = createFaceTracking(detector, reader, 1);
    await tracking.track(FRAME, 0.5);
    expect((await tracking.track(FRAME, 0.5)).length).toBe(1);
  });

  it('forgets the faces on reset(), also for a call in flight', async () => {
    const { faces, detector, reader, reads } = standIns();
    faces.found = [detection(100)];
    const tracking = createFaceTracking(detector, reader, 1);
    await tracking.track(FRAME, 0.5);
    tracking.reset();
    await tracking.track(FRAME, 0.5);
    // The call finds the face, but the reset() made during it wins.
    const inFlight = tracking.track(FRAME, 0.5);
    tracking.reset();
    await inFlight;
    await tracking.track(FRAME, 0.5);
    expect(reads()).toEqual([[], [], [found(100)], []]);
  });

  it('gives both models the frame before the call returns', () => {
    const { detector, reader } = standIns();
    const tracking = createFaceTracking(detector, reader, 1);
    void tracking.track(FRAME, 0.5);
    expect(reader.read).toHaveBeenCalledWith(FRAME, []);
    expect(detector.detect).toHaveBeenCalledWith(FRAME);
  });

  it('reads where the last finished call left the faces when calls overlap', async () => {
    const { faces, detector, reader, reads } = standIns();
    faces.found = [detection(100)];
    const tracking = createFaceTracking(detector, reader, 1);
    const calls = [tracking.track(FRAME, 0.5), tracking.track(FRAME, 0.5)];
    expect(await Promise.all(calls)).toEqual([[], []]);
    expect((await tracking.track(FRAME, 0.5)).length).toBe(1);
    expect(reads()).toEqual([[], [], [found(100)]]);
  });

  it.each(['read', 'detect'] as const)(
    'rejects the call whose %s fails, and runs the call after it',
    async (failing) => {
      const { faces, detector, reader } = standIns();
      faces.found = [detection(100)];
      const tracking = createFaceTracking(detector, reader, 1);
      (failing === 'read' ? reader.read : detector.detect).mockRejectedValueOnce(
        new Error('device lost'),
      );
      await expect(tracking.track(FRAME, 0.5)).rejects.toThrow('device lost');
      expect(await tracking.track(FRAME, 0.5)).toEqual([]);
      expect((await tracking.track(FRAME, 0.5)).length).toBe(1);
    },
  );
});
