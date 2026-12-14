/** Invalid cutoffs fail before a face checkpoint is fetched. */
import { expect, it } from 'vitest';
import { createFaceTracker } from '../../../../src/zoo/tasks/cv/faceTracking.ts';

it.each([
  { detectionThreshold: NaN },
  { detectionThreshold: -0.1 },
  { presenceThreshold: 1.1 },
  { presenceThreshold: Infinity },
])('rejects %o', async (options) => {
  await expect(createFaceTracker({ modelPath: 'missing', ...options })).rejects.toMatchObject({
    code: 'INVALID_ARGUMENT',
  });
});
