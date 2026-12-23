/** gpuUpload on a real device: it makes the buffer, so the Value's dispose()
 *  destroys it. */
import { expect, it } from 'vitest';
import { gpuUpload } from '../../../src/core/nn/loadStateDict.ts';
import { buffersSince, gpu, liveBuffers, requireFeature } from '../../gpu.ts';

const { root } = await gpu();

it.for([
  { name: 'f32', data: new Float32Array(4), dtype: 'f32' },
  { name: 'f16 halfword', data: new Uint16Array(4), dtype: 'f16' },
  { name: 'f32 to f16', data: new Float32Array(4), dtype: 'f16' },
  { name: 'quantW', data: new Uint32Array(4), dtype: 'quantW' },
] as const)('dispose() destroys the buffer of a $name upload', ({ data, dtype }, ctx) => {
  if (dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
  const before = liveBuffers();
  const v = gpuUpload(root)(data, { elems: 4, dtype, dims: [2, 2] });
  expect(buffersSince(before)).toHaveLength(1);
  v.dispose();
  expect(buffersSince(before)).toEqual([]);
});
