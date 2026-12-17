/** Parity manifest of the landmark model of MediaPipe's face landmarker:
 *  the released network run by LiteRT in f32 as the reference, on crops of
 *  MediaPipe's test photos of faces and of photos from COCO. */
import {
  COSINE_WITHIN_F16_NOISE,
  type ParityManifest,
  type Threshold,
} from '../../parity/manifest.ts';

/** Where the weights go on the Hub. tools/parity's
 *  face_landmarker_weights.py writes the file under the path of this URL. */
const FULL = {
  modelPath:
    'https://huggingface.co/software-mansion/runntime-face-landmarker/resolve/main/full/f16/model.safetensors',
} as const;

/** A probability within three times the f16 noise. */
const WITHIN_F16_NOISE = {
  value: 3,
  timesNoise: 'f16',
  source: 'three times the f16 noise in meta.json',
} as const satisfies Threshold;

export const FACE_LANDMARKER_PARITY = {
  family: 'face-landmarker',
  // MediaPipe's face landmarker, float16, version 1. The file is in no
  // repository with revisions: the revision is its sha1.
  reference: {
    repo: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
    revision: 'b1cacb6182437086a7234a9fc77de0499d1804da',
    dtype: 'f32',
  },
  inputs: {
    source:
      "4 of MediaPipe's test photos of faces from storage.googleapis.com/mediapipe-assets, each cropped 4 ways around the face MediaPipe's face detector scores best, then the first 25 COCO val2017 images under CC BY 2.0, each cropped around its best face",
    license: 'Apache-2.0, CC BY 2.0',
    count: 41,
  },
  // The reference presence from which a crop holds a face, MediaPipe's
  // default min_face_presence_confidence, and how many crops hold one: the
  // landmarks are compared on those.
  settings: { presence: 0.5, faceCrops: 16 },
  variants: [
    {
      name: 'FULL',
      config: FULL,
      thresholds: {
        // On the crops that hold a face: the landmarks in crop pixels, x
        // and y from the crop's middle.
        landmarksCosineDistance: {
          ...COSINE_WITHIN_F16_NOISE,
          knownIssue:
            'the map every block gives is 2 to 3 times as far from f64 as the f16 run the noise comes from, from the first conv on and with no block where it jumps, and the heads read the last map with no pooling: 82 times the noise in 1 − cos (4.5e-5 against 5.5e-7), 1.5 pixels of the 256 at most. The cause is not confirmed; the conv kernels summing in f16 is the suspect',
        },
        // On every crop, after the sigmoid.
        presenceError: {
          ...WITHIN_F16_NOISE,
          knownIssue:
            'the same distance of the last map: 11 times the noise (8.1e-3 against 7.6e-4), on the one crop whose presence sits mid-sigmoid (reference 0.853)',
        },
      },
    },
  ],
} as const satisfies ParityManifest;
