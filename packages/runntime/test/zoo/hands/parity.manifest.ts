/** Parity manifests of MediaPipe Hands, one per network: the released
 *  networks run by LiteRT in f32 as the reference. The palm detector reads
 *  photos from COCO, the hand landmarks detector crops of MediaPipe's test
 *  photos of hands and of the same COCO photos. */
import {
  COSINE_WITHIN_F16_NOISE,
  type ParityManifest,
  type Threshold,
} from '../../parity/manifest.ts';

/** Where the weights go on the Hub. tools/parity's hands_weights.py writes
 *  the file under the path of this URL. */
const FULL = {
  modelPath:
    'https://huggingface.co/software-mansion/runntime-hands/resolve/main/full/f16/model.safetensors',
} as const;

/** MediaPipe's hand landmarker, float16, version 1. The file is in no
 *  repository with revisions: the revision is its sha1. */
const REFERENCE = {
  repo: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  revision: '246b4c9d954a0c7fb3f752c6665a93e324fb8433',
  dtype: 'f32',
} as const;

/** A probability within three times the f16 noise. */
const WITHIN_F16_NOISE = {
  value: 3,
  timesNoise: 'f16',
  source: 'three times the f16 noise in meta.json',
} as const satisfies Threshold;

export const HANDS_PALM_PARITY = {
  family: 'hands-palm',
  reference: REFERENCE,
  inputs: {
    source:
      'COCO val2017 (Lin et al., 2014) from images.cocodataset.org: the first 25 images under CC BY 2.0, by image id',
    license: 'CC BY 2.0',
    count: 25,
  },
  variants: [
    {
      name: 'FULL',
      config: FULL,
      thresholds: {
        // On the raw scores of the 2016 anchors, with their mean subtracted.
        scoreCosineDistance: COSINE_WITHIN_F16_NOISE,
        // On the 18 box values of every anchor.
        boxCosineDistance: COSINE_WITHIN_F16_NOISE,
      },
    },
  ],
} as const satisfies ParityManifest;

export const HANDS_LANDMARKS_PARITY = {
  family: 'hands-landmarks',
  reference: REFERENCE,
  inputs: {
    source:
      "6 of MediaPipe's test photos of hands from storage.googleapis.com/mediapipe-assets, then the first 25 COCO val2017 images under CC BY 2.0, each cropped around the palm the detector scores best",
    license: 'Apache-2.0, CC BY 2.0',
    count: 31,
  },
  // The reference presence from which a crop holds a hand, MediaPipe's
  // default min_hand_presence_confidence, and how many crops hold one: the
  // landmarks and handedness are compared on those.
  settings: { presence: 0.5, handCrops: 11 },
  variants: [
    {
      name: 'FULL',
      config: FULL,
      thresholds: {
        // On the crops that hold a hand: the landmarks in crop pixels, x
        // and y from the crop's middle.
        landmarksCosineDistance: COSINE_WITHIN_F16_NOISE,
        // On the same crops: the landmarks in metres.
        worldCosineDistance: COSINE_WITHIN_F16_NOISE,
        // On every crop.
        presenceError: WITHIN_F16_NOISE,
        // On the crops that hold a hand: the runner returns no handedness
        // for the others.
        handednessError: WITHIN_F16_NOISE,
        handednessErrorEveryCrop: {
          ...WITHIN_F16_NOISE,
          knownIssue:
            'on a crop with no hand handedness sits mid-sigmoid, and the pooled features are 3 to 4.5 times as far from f64 as the f16 run the noise comes from: 4.6 times the noise on crop 8 (reference 0.4637, torch f16 0.4646, here 0.4753). The cause is not confirmed; the conv kernels summing in f16 is the suspect',
        },
      },
    },
  ],
} as const satisfies ParityManifest;
