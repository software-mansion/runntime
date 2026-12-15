/** Parity manifests of YOLO26 segment in sizes n, s and m. The reference,
 *  the inputs and the thresholds of boxes are those of detect. Segment adds
 *  the thresholds of masks and the reference's masks at the image's size. */
import { models } from '../../../src/zoo/models.ts';
import { BOXES, DETECTION, head, manifest, missed } from '../yolo26/parity.manifest.ts';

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
