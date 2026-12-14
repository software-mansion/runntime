/** The full tracker against Google's CPU Face Landmarker in image and video modes.
 *  tools/parity writes the local checkpoint under RUNNTIME_PARITY_DIR. */
import type { ParityManifest } from '../../parity/manifest.ts';

export const FACE_PARITY = {
  family: 'face',
  reference: {
    repo: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
    revision: 'b1cacb6182437086a7234a9fc77de0499d1804da',
    dtype: 'f32',
  },
  inputs: {
    source: "MediaPipe's portrait.jpg in portrait and landscape, five rotations each",
    license: 'MediaPipe test asset',
    count: 10,
  },
  variants: [
    {
      name: 'V1',
      config: { modelPath: 'file:///face/model.safetensors' },
      thresholds: {
        xy: {
          value: 1,
          source: 'one image pixel mean absolute error per frame at 400×500 or 480×320',
        },
        tracking: {
          value: 3,
          source:
            'three pixels of mean error per frame through the turn, with the same loss and recovery frames',
        },
        z: {
          value: 2,
          source: 'two pixels of relative depth per point on average, in the same frame units',
        },
        scores: {
          value: 0.03,
          source:
            'three percentage points mean absolute error across the 52 probabilities per frame',
        },
        pucker: {
          value: 0.05,
          source: 'five percentage points on the mouthPucker score per frame',
        },
      },
    },
  ],
} as const satisfies ParityManifest;
