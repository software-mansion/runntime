import { d } from 'typegpu';
import { describe, expect, it } from 'vitest';
import {
  SMALL_1X1_PXT,
  TILED_BKG,
  TILED_BN,
  TILED_MAX_BLOCKS,
  WG_1X1,
} from '../../../../src/core/kernels/conv/hwc4.ts';

/** WebGPU's default maxComputeWorkgroupStorageSize, in bytes. No kernel asks
 *  the device for more. */
const DEFAULT_WORKGROUP_STORAGE_BYTES = 16384;

describe('hwc4 conv kernels', () => {
  it.each([
    {
      name: 'the tiled kernel at its most channel blocks',
      // A K tile of weights, 4 vec4 per channel block, and one of input pixels.
      vec4s: TILED_BKG * TILED_MAX_BLOCKS * 4 + TILED_BKG * TILED_BN,
    },
    {
      name: 'the 1×1 split-K kernel',
      // Every thread's partial sums.
      vec4s: WG_1X1 * SMALL_1X1_PXT,
    },
  ])('$name fits its f32 workgroup storage in the default limit', ({ vec4s }) => {
    expect(vec4s * d.sizeOf(d.vec4f)).toBeLessThanOrEqual(DEFAULT_WORKGROUP_STORAGE_BYTES);
  });
});
