/** Parity manifest of BlazeFace: MediaPipe's released short-range face
 *  detector run by LiteRT in f32 as the reference, MediaPipe's test photos
 *  of faces and photos from COCO as inputs. */
import { models } from '../../../src/zoo/models.ts';
import {
  COSINE_WITHIN_F16_NOISE,
  type ParityManifest,
  type Threshold,
} from '../../parity/manifest.ts';

/** Why the outputs are further from the reference than the f16 noise. */
const SUMS_IN_F16 =
  "the conv kernels sum their taps in f16, and the reference's f16 run rounds each conv's sum once: the first conv is 0.0080 from f64 on COCO image 6818 here, as its taps summed in f16 in numpy are (0.0079), and 0.0010 rounded once. The 33 convs after it carry the difference on";

export const BLAZEFACE_PARITY = {
  family: 'blazeface',
  // MediaPipe's short-range face detector, float16, version 1. The file is
  // in no repository with revisions: the revision is its sha1.
  reference: {
    repo: 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite',
    revision: '8c86da89b94c25c3a05f95d6485d1b3d0e69db90',
    dtype: 'f32',
  },
  inputs: {
    source:
      "4 of MediaPipe's test photos of faces from storage.googleapis.com/mediapipe-assets, then the first 25 COCO val2017 images under CC BY 2.0, by image id",
    license: 'Apache-2.0, CC BY 2.0',
    count: 29,
  },
  // The score from which an anchor holds a face, MediaPipe's default
  // min_detection_confidence, and how many images the reference finds a
  // face in.
  settings: { confidence: 0.5, imagesWithAFace: 4 },
  variants: [
    {
      name: 'SHORT_RANGE',
      config: models.faceDetection.BLAZEFACE.SHORT_RANGE,
      thresholds: {
        // On the raw scores of the 896 anchors, with their mean subtracted.
        scoreCosineDistance: { ...COSINE_WITHIN_F16_NOISE, knownIssue: SUMS_IN_F16 },
        // On the 16 box values of every anchor.
        boxCosineDistance: { ...COSINE_WITHIN_F16_NOISE, knownIssue: SUMS_IN_F16 },
        // On the confidence of every anchor, 0 to 1.
        confidenceError: {
          value: 3,
          timesNoise: 'f16',
          source: 'three times the f16 noise in meta.json',
          knownIssue: SUMS_IN_F16,
        },
        // On the faces of the images the reference finds one in: how far a
        // face's box and landmarks are from the reference's, as a share of
        // the input's 128 pixels. Infinite when an image holds another
        // number of faces.
        faceError: {
          value: 1e-2,
          source:
            "kKeypointErrorThreshold of MediaPipe's face_detector_test.cc, which its own detections have to stay within",
        },
      } satisfies Record<string, Threshold>,
    },
  ],
} as const satisfies ParityManifest;
