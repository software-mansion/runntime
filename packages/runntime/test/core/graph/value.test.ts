/** Value.dispose() without a device: it frees the buffer it owns once, and
 *  every later use of the Value throws. */
import { describe, expect, it, vi } from 'vitest';
import { evalValues, type Executor } from '../../../src/core/graph/evalCore.ts';
import { add, writeRows } from '../../../src/core/graph/ops.ts';
import { matrix, materialized, type GpuBufferRef } from '../../../src/core/graph/value.ts';
import { input, materializedInput } from './values.ts';

const DISPOSED = expect.objectContaining({
  code: 'RESOURCE_DISPOSED',
  message: expect.stringMatching(/the Value was disposed/),
});

/** Never reached: a disposed Value throws before the first dispatch. */
const ex = {} as Executor;

describe('Value.dispose', () => {
  it('frees the buffer once', () => {
    const free = vi.fn();
    const v = materialized(matrix(2, 2), {} as GpuBufferRef, free);
    v.dispose();
    v.dispose();
    expect(free).toHaveBeenCalledOnce();
    expect(v.state).toBe('released');
  });

  it.each([
    { name: 'materialized', make: () => materializedInput([2, 2]) },
    { name: 'pending', make: () => add(materializedInput([2, 2]), 1) },
  ])('ends a $name Value: its buffer, an eval and an op on it throw', ({ make }) => {
    const v = make();
    v.dispose();
    expect(() => v.buffer).toThrow(DISPOSED);
    expect(() => evalValues([v], ex)).toThrow(DISPOSED);
    expect(() => evalValues([add(v, 1)], ex)).toThrow(DISPOSED);
  });

  it('makes a write into a disposed dst throw', () => {
    const dst = materializedInput([4, 2]);
    dst.dispose();
    expect(() => evalValues([writeRows(dst, input([1, 2]), 0)], ex)).toThrow(DISPOSED);
  });
});
