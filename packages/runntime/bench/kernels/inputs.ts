/** Input builders shared by the kernel A/B cases. Random data comes from
 *  `Version.rand`, so A and B get the same numbers. */
import type { Version } from '../ab.ts';
import {
  packConvHwc4,
  packDwHwc4,
  packQuantW,
  type EagerDtype,
  type Value,
  type ValueMeta,
} from '../../src/core/internal.ts';

type Float = 'f32' | 'f16';

export function mat(rows: number, cols: number, dtype: EagerDtype = 'f32'): ValueMeta {
  return { elems: rows * cols, dtype, dims: [rows, cols] };
}

export function chw(c: number, h: number, w: number, dtype: Float = 'f32'): ValueMeta {
  return { elems: c * h * w, dtype, dims: [c, h, w] };
}

/** A random [rows, cols] input. */
export function randMat(version: Version, rows: number, cols: number, dtype: Float = 'f32'): Value {
  return version.upload(version.rand(rows * cols), mat(rows, cols, dtype));
}

/** A random image already stored hwc4, f16 by default, padding lanes zero. */
export function randHwc4(
  version: Version,
  c: number,
  h: number,
  w: number,
  dtype: Float = 'f16',
): Value {
  const meta = version.lib.hwc4Meta(c, h, w, dtype);
  const c4 = meta.elems / (h * w);
  const vals = version.rand(h * w * c);
  const data = new Float32Array(meta.elems);
  for (let p = 0; p < h * w; p++) {
    for (let ch = 0; ch < c; ch++) data[p * c4 + ch] = vals[p * c + ch]!;
  }
  return version.upload(data, meta);
}

/** A conv2d weight from random torch-layout [cOut, cIn/groups, k, k]. Both
 *  versions get it packed by this checkout's packer: the layout is the
 *  kernels' contract, so A and B read the same tiles. */
export function convWeight(
  version: Version,
  cOut: number,
  cIn: number,
  k: number,
  groups = 1,
  dtype: Float = 'f16',
): Value {
  const values = version.rand(cOut * (cIn / groups) * k * k);
  const src = dtype === 'f16' ? version.lib.f32ArrayToF16Bits(values).data : values;
  const packed = groups > 1 ? packDwHwc4(src, cIn, k, k) : packConvHwc4(src, cOut, cIn, k, k);
  const meta: ValueMeta = {
    elems: cOut * (cIn / groups) * k * k,
    dtype,
    dims: [cOut, (cIn / groups) * k * k],
    layout: 'hwc4',
  };
  const { lib, root } = version;
  return version.freeAfterCase(
    lib.materialized(
      meta,
      packed instanceof Uint16Array ? lib.uploadF16(root, packed) : lib.uploadF32(root, packed),
    ),
  );
}

/** A quantized [E·K, O] weight and its f32 scales [E·K/groupSize, O]. Both
 *  versions get words from this checkout's packer: the layout is the
 *  kernels' contract, so A and B read the same words. */
export function quantWeight(
  version: Version,
  e: number,
  k: number,
  o: number,
  bits: 8 | 4,
  groupSize: number,
): { w: Value; scales: Value } {
  const half = 2 ** (bits - 1);
  const ints = Int8Array.from({ length: e * k * o }, (_, i) => ((i * 37 + 11) % (2 * half)) - half);
  // Each expert is its own run of tiles, so the experts pack one by one.
  const words = new Uint32Array((e * k * o * bits) / 32);
  for (let x = 0; x < e; x++) {
    const expert = packQuantW(ints.subarray(x * k * o, (x + 1) * k * o), k, o, bits);
    words.set(expert, x * expert.length);
  }
  const raw = version.rand((e * k * o) / groupSize).map((x) => Math.abs(x) * 0.01 + 1e-3);
  const w = version.freeAfterCase(
    version.lib.materialized(
      { elems: words.length, dtype: 'quantW', dims: [e * k, o] },
      version.lib.uploadU32(version.root, words),
    ),
  );
  const scales = version.upload(raw, mat((e * k) / groupSize, o));
  return { w, scales };
}

/** One routed layer of moeUp or moeDown for E experts, in the layout
 *  `runntime quantize` writes: the ints of [E·K, cols] row-major at `bits`
 *  each, lowest bits first, f32 scales [E·cols/groupSize, K] and a bias
 *  [E, cols]. */
export function expertWeight(
  version: Version,
  e: number,
  k: number,
  cols: number,
  bits: 8 | 4,
  groupSize: number,
): { w: Value; scales: Value; bias: Value } {
  const half = 2 ** (bits - 1);
  const words = new Uint32Array((e * k * cols * bits) / 32);
  for (let i = 0; i < e * k * cols; i++) {
    const int = ((i * 37 + 11) % (2 * half)) - half;
    const bit = i * bits;
    words[bit >> 5] = words[bit >> 5]! | ((int & (2 * half - 1)) << (bit & 31));
  }
  const w = version.freeAfterCase(
    version.lib.materialized(
      { elems: words.length, dtype: 'quantW', dims: [e * k, cols] },
      version.lib.uploadU32(version.root, words),
    ),
  );
  const raw = version.rand((e * k * cols) / groupSize).map((x) => Math.abs(x) * 0.01 + 1e-3);
  const scales = version.upload(raw, mat((e * cols) / groupSize, k));
  return { w, scales, bias: randMat(version, e, cols) };
}

/** topk's packed [tokens, 8] output over `experts` experts: 4 expert ids,
 *  then 4 gate weights. */
export function expertRoute(tokens: number, experts: number): Float32Array {
  const route = new Float32Array(tokens * 8);
  for (let t = 0; t < tokens; t++) {
    for (let slot = 0; slot < 4; slot++) {
      route[t * 8 + slot] = (t * 7919 + slot * 31) % experts;
      route[t * 8 + 4 + slot] = 0.25;
    }
  }
  return route;
}

/** Integer ids in [0, n) as f32, the form gatherRowsFrom and matmulGather take. */
export function ids(count: number, n: number): Float32Array {
  return Float32Array.from({ length: count }, (_, i) => (i * 7919) % n);
}
