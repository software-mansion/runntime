/** HWC4 boundary conversions. HWC4 is internal storage: models enter it once
 *  after upload, run the conv-shaped graph inside it, and leave before anything
 *  row-major. The conversions fold the dtype change into the same dispatch. */

import { hwc4Meta, pending, Value } from '../value.ts';
import { hwc4Dtype, wantHwc4, wantHwc4F16 } from './shared.ts';

/** A row-major [C, H, W] float tensor as an hwc4 image stored as `dtype`,
 *  f16 by default. The channels pad with zeros to a multiple of 4. */
export function toHwc4(x: Value, dtype: 'f32' | 'f16' = 'f16'): Value {
  const dims = x.shape.dims;
  const from = x.shape.dtype;
  if (x.shape.layout !== undefined) {
    throw new Error(`toHwc4: input is already stored '${x.shape.layout}'`);
  }
  if (!dims || dims.length !== 3 || (from !== 'f32' && from !== 'f16')) {
    throw new Error(
      `toHwc4: expected a 3D float CHW tensor, got dims=${JSON.stringify(dims)} dtype=${from}`,
    );
  }
  const [c, h, w] = dims as [number, number, number];
  return pending(hwc4Meta(c, h, w, dtype), 'toHwc4', [x]);
}

/** Per-channel affine in hwc4 storage: out = x·scale (+ shift), with f32 [C]
 *  tables. Running it in-layout replaces a reshape and column-broadcast round
 *  trip. Throws for an f32 image. */
export function channelAffine(x: Value, scale: Value, shift?: Value): Value {
  const [c, h, w] = wantHwc4F16('channelAffine', x);
  for (const [name, t] of [
    ['scale', scale],
    ['shift', shift],
  ] as const) {
    if (t && (t.shape.dtype !== 'f32' || t.shape.elems !== c)) {
      throw new Error(
        `channelAffine: ${name} must be f32 with ${c} elems, got ${t.shape.elems} ${t.shape.dtype}`,
      );
    }
  }
  const inputs = shift ? [x, scale, shift] : [x, scale];
  return pending(hwc4Meta(c, h, w), 'channelAffineHwc4', inputs, undefined, [shift ? 1 : 0]);
}

/** torch's PReLU in hwc4 storage: out = max(x, 0) + slope·min(x, 0), with an
 *  f32 [C] `slope` table, one slope per channel. Throws for an f32 image. */
export function prelu(x: Value, slope: Value): Value {
  const [c, h, w] = wantHwc4F16('prelu', x);
  if (slope.shape.dtype !== 'f32' || slope.shape.elems !== c) {
    throw new Error(
      `prelu: slope must be f32 with ${c} elems, got ${slope.shape.elems} ${slope.shape.dtype}`,
    );
  }
  return pending(hwc4Meta(c, h, w), 'preluHwc4', [x, slope]);
}

/** Padding lanes are dropped. */
export function toChw(x: Value, dtype: 'f32' | 'f16'): Value {
  const [c, h, w] = wantHwc4('toChw', x);
  return pending({ elems: c * h * w, dtype, dims: [c, h, w] }, 'toChw', [x]);
}

/** An hwc4 image as row-major [H, W, C], in its own dtype: torch's
 *  permute(1, 2, 0) of the [C, H, W] image. Throws unless C is a
 *  multiple of 4, since the padding lanes are not dropped. */
export function toHwc(x: Value): Value {
  const [c, h, w] = wantHwc4('toHwc', x);
  if (c % 4 !== 0) {
    throw new Error(`toHwc: channels must be a multiple of 4, got ${c}; toChw() takes any count`);
  }
  return pending({ elems: h * w * c, dtype: hwc4Dtype(x), dims: [h, w, c] }, 'reshape', [x]);
}

/** A row-major [H, W, C] float tensor as an hwc4 image [C, H, W], in its own
 *  dtype: the inverse of toHwc(). No copy, since the bytes are the same.
 *  Throws unless C is a multiple of 4. */
export function fromHwc(x: Value): Value {
  const dims = x.shape.dims;
  const dtype = x.shape.dtype;
  if (x.shape.layout !== undefined) {
    throw new Error(`fromHwc: input is already stored '${x.shape.layout}'`);
  }
  if (!dims || dims.length !== 3 || (dtype !== 'f32' && dtype !== 'f16')) {
    throw new Error(
      `fromHwc: expected a 3D float HWC tensor, got dims=${JSON.stringify(dims)} dtype=${dtype}`,
    );
  }
  const [h, w, c] = dims as [number, number, number];
  if (c % 4 !== 0) {
    throw new Error(
      `fromHwc: channels must be a multiple of 4, got ${c}; toHwc4() takes any count`,
    );
  }
  return pending(hwc4Meta(c, h, w, dtype), 'reshape', [x]);
}
