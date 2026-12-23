/** Stand-in inputs for graph tests, with no GPU. Op tests use pending Values
 *  with no op behind them; eval tests use materialized ones on stub buffers. */
import {
  newValue,
  pending,
  type EagerDtype,
  type GpuBufferRef,
  type Value,
  type ValueMeta,
} from '../../../src/core/graph/value.ts';

/** The meta an op should produce for a row-major tensor of `dims`. */
export function meta(dims: number[], dtype: EagerDtype = 'f32'): ValueMeta {
  return { elems: dims.reduce((a, b) => a * b, 1), dtype, dims };
}

/** A Value already on the GPU, in a stub buffer. `free` is what its dispose()
 *  runs. */
export function stubValue(shape: ValueMeta, buffer: object = {}, free?: () => void): Value {
  return newValue(shape, buffer as GpuBufferRef, undefined, free);
}

/** A row-major input of the given shape. */
export function input(dims: number[], dtype: EagerDtype = 'f32'): Value {
  return pending(meta(dims, dtype), 'reshape', []);
}

/** The meta of an hwc4-stored image, [C, H, W], f16 by default: channels
 *  padded up to a multiple of 4. Written out rather than taken from hwc4Meta,
 *  which the ops use, so a bug there fails here. */
function hwc4ImageMeta(c: number, h: number, w: number, dtype: 'f32' | 'f16' = 'f16'): ValueMeta {
  const elems = h * w * Math.ceil(c / 4) * 4;
  return { elems, dtype, dims: [c, h, w], layout: 'hwc4' };
}

/** An hwc4-stored image input, [C, H, W], f16 by default. */
export function hwc4Input(c: number, h: number, w: number, dtype: 'f32' | 'f16' = 'f16'): Value {
  return pending(hwc4ImageMeta(c, h, w, dtype), 'toHwc4', []);
}

/** An hwc4-stored f16 image, [C, H, W], already on the GPU in a stub buffer. */
export function materializedHwc4Input(c: number, h: number, w: number): Value {
  return stubValue(hwc4ImageMeta(c, h, w));
}

/** A quantized weight of logical [rows, cols]: `bits`-wide values packed into
 *  u32 words. */
export function quantWeight(rows: number, cols: number, bits: 8 | 4): Value {
  const elems = (rows * cols) / (32 / bits);
  return pending({ elems, dtype: 'quantW', dims: [rows, cols] }, 'reshape', []);
}

/** A caller-owned input that is already on the GPU. Nothing reads the buffer,
 *  only its identity matters, so a stub stands in for it. */
export function materializedInput(dims: number[], dtype: EagerDtype = 'f32'): Value {
  return stubValue(meta(dims, dtype));
}
