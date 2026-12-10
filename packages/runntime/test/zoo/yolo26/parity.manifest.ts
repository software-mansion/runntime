/** Parity manifests of YOLO26 detect, segment and pose in sizes n, s and m:
 *  the ultralytics model in f32 as the reference, photos from COCO and one
 *  image of a single colour as inputs. The hosted files hold the upstream
 *  weights, which are f16. Each task and size has its own references. */
import { models } from '../../../src/zoo/models.ts';
import type { ModelConfig, ParityManifest, Threshold } from '../../parity/manifest.ts';

const SIZES = { N: 'n', S: 's', M: 'm' } as const;

/** A share of at most 2%: of the boxes of both sides left without a box
 *  of the other side of the same class at IoU >= 0.95, and of what a task
 *  or a level compares the same way. */
const missed = (source: string) => ({ value: 0.02, source }) as const;
const DETECTION = 'methodology default for f16 detection: >= 98% of boxes at IoU >= 0.95';

// Level A: what the head gives for the reference's own input, on the
// anchors the reference scores from the runners' default confidence up.
// Its limits are level B's, not the reference's f16 noise.
const F16_SUMS =
  'not the f16 noise of the reference: runntime sums the 3×3 convolutions in f16 by design';
/** Level B's limit, for what the head gives. */
const head = (derivation: string) => missed(`${derivation}; ${F16_SUMS}`);
/** How close to the confidence a score is a near-tie. */
const SCORE = {
  value: 0.01,
  source:
    'chosen, not a bound on the score error: a class or a box the reference scores within 0.01 of the confidence may fall on either side of it. The 3×3 convolutions summed in f16 move single scores by far more, between neighbouring anchors of one object, and those count as changed or missed',
} as const;
const BOXES = {
  // Level B pairs boxes at IoU >= 0.95: an anchor's box under that could
  // not pair with the reference's.
  headBoxesMissed: head(`${DETECTION}, applied to the box of each anchor the reference keeps`),
  // Level B counts the boxes only one side has: a class of an anchor only
  // one side keeps at the default confidence is one.
  detectionsChanged: head(
    `${DETECTION}, applied to the classes of an anchor one side keeps at the default confidence and the other does not`,
  ),
} as const;

const manifest = <F extends string, S extends keyof typeof SIZES>(
  family: F,
  size: S,
  config: ModelConfig,
  thresholds: Readonly<Record<string, Threshold>>,
  settings: Readonly<Record<string, string>> = {},
) =>
  ({
    family: `${family}-${SIZES[size]}`,
    reference: {
      repo: 'Ultralytics/YOLO26',
      revision: '070ac3c51435984d992ba92eb3f234daf4e4500d',
      dtype: 'f32',
    },
    inputs: {
      source:
        'COCO val2017 (Lin et al., 2014) from images.cocodataset.org: the first 25 images under CC BY 2.0, by image id, and one image of a single colour made by the script',
      license: 'CC BY 2.0',
      count: 26,
    },
    // The checkpoint's size and how predict runs, as runntime does: on a
    // square input and with the head that needs no NMS. It keeps what
    // scores above `confidence`.
    settings: { size: SIZES[size], confidence: 0.25, rect: 'off', nms: 'off', ...settings },
    variants: [
      {
        name: size,
        config,
        thresholds: { ...thresholds, boxesMissed: missed(DETECTION) },
        // A class of an anchor or a box the reference scores less than
        // this from the confidence the test asks for is a near-tie.
        margins: { score: SCORE },
      },
    ],
  }) as const satisfies ParityManifest;

const { YOLO26 } = models.objectDetection;
// DEFAULT loads the N file.
export const YOLO26_N_PARITY = manifest('yolo26', 'N', YOLO26.N, BOXES);
export const YOLO26_S_PARITY = manifest('yolo26', 'S', YOLO26.S, BOXES);
export const YOLO26_M_PARITY = manifest('yolo26', 'M', YOLO26.M, BOXES);

const SEGMENT = {
  ...BOXES,
  // The coefficients and the prototypes through the mask they give in the
  // reference's box, at the prototypes' size on both sides.
  headMasksMissed: head(`${DETECTION}, applied to the mask of each anchor the reference keeps`),
  // Level B. runntime gives a mask at the prototypes' size, by the design
  // of its API, the reference at the image's: a runner's mask is compared
  // with the one runntime's steps give from the reference's coefficients,
  // prototypes and box.
  masksMissed: missed(
    `${DETECTION}, applied to the masks of paired boxes as IoU >= 0.95 with the mask runntime's steps give from the reference's coefficients, prototypes and box: runntime gives masks at the prototypes' size by design`,
  ),
} as const;
// The reference's masks are at the image's size.
const MASKS = { retinaMasks: 'on' } as const;
const { YOLO26_SEG } = models.instanceSegmentation;
export const YOLO26_SEG_N_PARITY = manifest('yolo26-seg', 'N', YOLO26_SEG.N, SEGMENT, MASKS);
export const YOLO26_SEG_S_PARITY = manifest('yolo26-seg', 'S', YOLO26_SEG.S, SEGMENT, MASKS);
export const YOLO26_SEG_M_PARITY = manifest('yolo26-seg', 'M', YOLO26_SEG.M, SEGMENT, MASKS);

const POSE = {
  ...BOXES,
  // OKS takes a keypoint's error relative to the area of its object, 0.53
  // of its box's as in ultralytics' pose validation, and level B asks 0.95
  // of it. Visibilities have no gate, as level B has none.
  headPosesMissed: head(
    `${DETECTION}, applied to the keypoints of each anchor the reference keeps as OKS >= 0.95`,
  ),
  posesMissed: missed(`${DETECTION}, applied to the keypoints of paired boxes as OKS >= 0.95`),
} as const;
const { YOLO26_POSE } = models.keypointDetection;
export const YOLO26_POSE_N_PARITY = manifest('yolo26-pose', 'N', YOLO26_POSE.N, POSE);
export const YOLO26_POSE_S_PARITY = manifest('yolo26-pose', 'S', YOLO26_POSE.S, POSE);
export const YOLO26_POSE_M_PARITY = manifest('yolo26-pose', 'M', YOLO26_POSE.M, POSE);
