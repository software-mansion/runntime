/** Parity manifests of YOLO26 pose in sizes n, s and m. The reference, the
 *  inputs and the thresholds of boxes are those of detect. Pose adds the
 *  thresholds of keypoints. */
import { models } from '../../../src/zoo/models.ts';
import { BOXES, DETECTION, head, manifest, missed } from '../yolo26/parity.manifest.ts';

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
