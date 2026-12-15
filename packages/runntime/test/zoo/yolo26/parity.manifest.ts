/** Parity manifests of YOLO26 detect in sizes n, s and m, and what the
 *  manifests of segment and pose share with them: the ultralytics model in
 *  f32 as the reference, photos from COCO and one image of a single colour
 *  as inputs. The hosted files hold the upstream weights, which are f16.
 *  Each task and size has its own references. */
import { models } from '../../../src/zoo/models.ts';
import type { ModelConfig, ParityManifest, Threshold } from '../../parity/manifest.ts';

const SIZES = { N: 'n', S: 's', M: 'm' } as const;

/** A share of at most 2%: of the boxes of both sides left without a box
 *  of the other side of the same class at IoU >= 0.95, and of what a task
 *  or a level compares the same way. */
export const missed = (source: string) => ({ value: 0.02, source }) as const;
export const DETECTION = 'methodology default for f16 detection: >= 98% of boxes at IoU >= 0.95';

// Level A: what the head gives for the reference's own input, on the
// anchors the reference scores from the runners' default confidence up.
// Its limits are level B's, not the reference's f16 noise.
const F16_SUMS =
  'not the f16 noise of the reference: runntime sums the 3×3 convolutions in f16 by design';
/** Level B's limit, for what the head gives. */
export const head = (derivation: string) => missed(`${derivation}; ${F16_SUMS}`);
/** How close to the confidence a score is a near-tie. */
const SCORE = {
  value: 0.01,
  source:
    'chosen, not a bound on the score error: a class or a box the reference scores within 0.01 of the confidence may fall on either side of it. The 3×3 convolutions summed in f16 move single scores by far more, between neighbouring anchors of one object, and those count as changed or missed',
} as const;
/** The thresholds every task has: the box of an anchor and which anchors
 *  are kept. */
export const BOXES = {
  // Level B pairs boxes at IoU >= 0.95: an anchor's box under that could
  // not pair with the reference's.
  headBoxesMissed: head(`${DETECTION}, applied to the box of each anchor the reference keeps`),
  // Level B counts the boxes only one side has: a class of an anchor only
  // one side keeps at the default confidence is one.
  detectionsChanged: head(
    `${DETECTION}, applied to the classes of an anchor one side keeps at the default confidence and the other does not`,
  ),
} as const;

/** The manifest of one task and size: the reference, inputs and settings
 *  the tasks share, with the thresholds of the task. */
export const manifest = <F extends string, S extends keyof typeof SIZES>(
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
