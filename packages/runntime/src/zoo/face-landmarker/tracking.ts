/** Faces followed through the frames of a video, as MediaPipe's face
 *  landmarker follows them: a face detector finds a face once, and the
 *  landmark model then reads it from frame to frame, in the square its
 *  landmarks of the frame before give. */

import type { ImageRegion } from '../../core/internal.ts';
import type { SsdDetection } from '../shared/ssd.ts';
import {
  landmarksToImage,
  regionFromDetection,
  regionFromLandmarks,
  withFoundFaces,
  type FacePoint,
} from './pipeline.ts';
import type { FaceLandmarksReader } from './reader.ts';

/** What follows faces needs of a face detector. */
export interface FaceDetector {
  /** The faces in `source`, in its pixels, best first, as BlazeFace gives
   *  them: the first two keypoints of each are its eyes. Submits its GPU
   *  work before it returns: an external texture is gone after the task
   *  that made the call. */
  detect(source: GPUTexture | GPUExternalTexture): Promise<readonly SsdDetection[]>;
}

/** One face in the frame. */
export interface TrackedFace {
  /** How sure the landmark model is that this is a face, 0 to 1. */
  readonly presence: number;
  /** The 478 landmarks, in the model's order. A landmark outside the frame
   *  keeps its position. */
  readonly landmarks: readonly FacePoint[];
}

/** The faces of one video, followed from frame to frame. */
export interface FaceTracking {
  /** The faces in `source`, the next frame of one video: those followed
   *  whose presence is over `presenceThreshold`, 0 to 1. A face that enters
   *  the picture is found on one frame and has its landmarks from the next.
   *  The detector runs only while fewer than `maxFaces` faces are followed.
   *  Both models submit before the call returns. A call reads the faces
   *  where the last finished call left them: made before the call before
   *  it has resolved, it looks where that call looked. */
  track(source: GPUTexture | GPUExternalTexture, presenceThreshold: number): Promise<TrackedFace[]>;
  /** Forgets the faces followed so far, for a new video. */
  reset(): void;
}

/** Follows up to `maxFaces` faces with `detector` and `reader`, which the
 *  caller owns and disposes. `reader` has to read `maxFaces` regions. */
export function createFaceTracking(
  detector: FaceDetector,
  reader: FaceLandmarksReader,
  maxFaces: number,
): FaceTracking {
  /** Where to read each followed face in the next frame. */
  let regions: ImageRegion[] = [];
  /** How many times reset() ran. A call that finishes after a reset() made
   *  during it leaves `regions` alone. */
  let resets = 0;
  // Calls finish one after another, so `regions` end as the last call left them.
  let queue: Promise<unknown> = Promise.resolve();
  return {
    track(source, presenceThreshold) {
      const read = regions;
      const resetsBefore = resets;
      const readings = reader.read(source, read);
      const detections = read.length < maxFaces ? detector.detect(source) : Promise.resolve([]);
      // Awaited below, after the calls before this one: a failure before
      // then is reported there, not as an unhandled rejection.
      readings.catch(() => undefined);
      detections.catch(() => undefined);
      const job = queue.then(async () => {
        const faces: TrackedFace[] = [];
        (await readings).forEach((reading, i) => {
          // As MediaPipe: a presence on the threshold is not over it.
          if (!(reading.presence > presenceThreshold)) return;
          faces.push({
            presence: reading.presence,
            landmarks: landmarksToImage(read[i]!, reading.landmarks),
          });
        });
        const next = withFoundFaces(
          faces.map((face) => regionFromLandmarks(face.landmarks)),
          (await detections).map(regionFromDetection),
          maxFaces,
        );
        if (resets === resetsBefore) regions = next;
        return faces;
      });
      queue = job.catch(() => undefined);
      return job;
    },
    reset() {
      regions = [];
      resets++;
    },
  };
}
