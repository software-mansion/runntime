/** YOLO26 pose n, s and m against ultralytics on the same images: the
 *  head's outputs, and the people and keypoints createKeypointDetector
 *  finds. */
import { createKeypointDetector } from '../../../src/zoo/index.ts';
import { COCO_LANDMARKS } from '../../../src/zoo/yolo26/pipeline.ts';
import { gpu } from '../../gpu.ts';
import { oks } from '../../parity/metrics.ts';
import {
  YOLO26_POSE_M_PARITY,
  YOLO26_POSE_N_PARITY,
  YOLO26_POSE_S_PARITY,
} from '../yolo26/parity.manifest.ts';
import {
  cell,
  CONFIDENCE,
  leastCell,
  OKS,
  OKS_AREA,
  runYolo26,
  under,
  underCell,
  VISIBLE,
} from '../yolo26/parity.ts';

await gpu();

const clamp = (value: number, most: number) => Math.min(most, Math.max(0, value));

await runYolo26({
  manifests: [YOLO26_POSE_N_PARITY, YOLO26_POSE_S_PARITY, YOLO26_POSE_M_PARITY],
  create: (config, modelPath) => createKeypointDetector({ ...config, modelPath }),
  find: async (runner, image) =>
    (await runner.detectKeypoints(image, { confidenceThreshold: CONFIDENCE })).map(
      ({ box, confidence, landmarks }) => ({
        ...box,
        score: confidence,
        // The one class, person.
        classId: 0,
        // The reference keeps its keypoints inside the image.
        keypoints: COCO_LANDMARKS.map((name) => ({
          x: clamp(landmarks[name].x, image.width),
          y: clamp(landmarks[name].y, image.height),
          visibility: landmarks[name].confidence,
        })),
      }),
    ),
  compare(pairs) {
    const similarities: number[] = [];
    const visibilityErrors: number[] = [];
    for (const { got, want } of pairs) {
      const [xmin, ymin, xmax, ymax] = want.box;
      const similarity = oks(
        got.keypoints,
        want.keypoints!.map(([x, y]) => ({ x, y })),
        want.keypoints!.map(([, , visibility]) => visibility >= VISIBLE),
        OKS_AREA * (xmax - xmin) * (ymax - ymin),
      );
      // NaN: the reference sees none of the keypoints.
      if (!Number.isNaN(similarity)) similarities.push(similarity);
      want.keypoints!.forEach(([, , visibility], k) =>
        visibilityErrors.push(Math.abs(got.keypoints[k]!.visibility - visibility)),
      );
    }
    if (similarities.length === 0) {
      throw new Error('no pair with a keypoint the reference sees, nothing to compare');
    }
    return {
      cells: {
        'OKS of a pair (mean / min)': leastCell(similarities),
        [`poses under OKS ${OKS}`]: underCell(similarities, OKS),
        'not gated: visibility error of a keypoint (mean / p99 / max)': cell(visibilityErrors),
      },
      metrics: { posesMissed: under(similarities, OKS) },
    };
  },
  broken: 'model.0.bn.running_var',
});
