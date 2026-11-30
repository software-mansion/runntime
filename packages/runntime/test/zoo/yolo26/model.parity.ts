/** YOLO26 detect n, s and m against ultralytics on the same images: the
 *  head's outputs, and the boxes createObjectDetector finds. */
import { createObjectDetector } from '../../../src/zoo/index.ts';
import { gpu } from '../../gpu.ts';
import { YOLO26_M_PARITY, YOLO26_N_PARITY, YOLO26_S_PARITY } from './parity.manifest.ts';
import { CONFIDENCE, runYolo26 } from './parity.ts';

await gpu();

await runYolo26({
  manifests: [YOLO26_N_PARITY, YOLO26_S_PARITY, YOLO26_M_PARITY],
  create: (config, modelPath) => createObjectDetector({ ...config, modelPath }),
  find: async (runner, image) =>
    (await runner.detectObjects(image, { confidenceThreshold: CONFIDENCE })).map(
      ({ box, confidence, classId }) => ({ ...box, score: confidence, classId }),
    ),
  broken: 'model.0.bn.running_var',
});
