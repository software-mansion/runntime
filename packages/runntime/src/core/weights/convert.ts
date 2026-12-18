/** A torch [cOut, cIn, k] conv1d weight as tap-major [k·cIn, cOut]. A pure
 *  permutation, so f16 halfwords move as they are. */
export function convToTapMajor(
  src: Float32Array | Uint16Array,
  cOut: number,
  cIn: number,
  k: number,
): Float32Array | Uint16Array {
  if (src.length !== cOut * cIn * k) {
    throw new Error(`convToTapMajor: length ${src.length} != ${cOut}×${cIn}×${k}`);
  }
  const out =
    src instanceof Uint16Array ? new Uint16Array(src.length) : new Float32Array(src.length);
  for (let cout = 0; cout < cOut; cout++) {
    for (let cin = 0; cin < cIn; cin++) {
      for (let tap = 0; tap < k; tap++) {
        out[(tap * cIn + cin) * cOut + cout] = src[cout * cIn * k + cin * k + tap]!;
      }
    }
  }
  return out;
}

export function bf16ToF32(src: Uint16Array): Float32Array {
  const out = new Float32Array(src.length);
  const u32 = new Uint32Array(out.buffer);
  for (let i = 0; i < src.length; i++) u32[i] = src[i]! << 16;
  return out;
}

export function f16BitsToF32(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exp = (bits >>> 10) & 0x1f;
  const mant = bits & 0x3ff;
  if (exp === 0) return sign * mant * 2 ** -24; // subnormal
  if (exp === 31) return mant ? NaN : sign * Infinity;
  return sign * (1 + mant / 1024) * 2 ** (exp - 15);
}

/** Whether the engine has Float16Array, which converts natively. React
 *  Native's Hermes and browsers before Chrome 135, Firefox 129 and Safari 18.2
 *  have none. Asked on every call, so a polyfill installed after import counts. */
const hasFloat16Array = (): boolean => typeof Float16Array !== 'undefined';

/** The f32 value of each of the 65,536 f16 bit patterns, built on the first
 *  f16ToF32 call in an engine without Float16Array. */
let f16Values: Float32Array | undefined;

/** f16 bits as f32 values: through Float16Array where the engine has it, from
 *  a lookup table elsewhere. */
export function f16ToF32(src: Uint16Array): Float32Array {
  if (hasFloat16Array()) {
    return new Float32Array(new Float16Array(src.buffer, src.byteOffset, src.length));
  }
  f16Values ??= Float32Array.from({ length: 0x10000 }, (_, bits) => f16BitsToF32(bits));
  const values = f16Values;
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = values[src[i]!]!;
  return out;
}

/** f16 bit patterns without the sign bit: the largest finite value (65504),
 *  infinity and the quiet NaN. */
const F16_MAX_BITS = 0x7bff;
const F16_INF_BITS = 0x7c00;
const F16_NAN_BITS = 0x7e00;

/** The largest finite f16. */
const F16_MAX = 65504;

/** The f16 nearest to the f32 with bit pattern `x`, ties to even. A finite
 *  overflow clamps to ±65504 instead of ±Inf and every NaN comes out quiet. */
function f32BitsToF16Bits(x: number): number {
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | (mant ? F16_NAN_BITS : F16_INF_BITS);
  let e = exp - 127 + 15;
  if (e >= 31) return sign | F16_MAX_BITS;
  if (e <= 0) {
    if (e < -10) return sign; // underflows to zero
    mant |= 0x800000;
    const shift = 14 - e;
    const half = 1 << (shift - 1);
    const rounded = (mant + half - 1 + ((mant >>> shift) & 1)) >>> shift;
    return sign | rounded;
  }
  const half = 0x1000;
  mant = mant + half - 1 + ((mant >>> 13) & 1);
  if (mant & 0x800000) {
    mant = 0;
    e += 1;
    if (e >= 31) return sign | F16_MAX_BITS;
  }
  return sign | (e << 10) | (mant >>> 13);
}

const f32Scratch = new Float32Array(1);
const f32ScratchBits = new Uint32Array(f32Scratch.buffer);

export function f32ToF16Bits(value: number): number {
  f32Scratch[0] = value;
  return f32BitsToF16Bits(f32ScratchBits[0]!);
}

/** `src` as f16 bits, each value converted as f32ToF16Bits does, and how many
 *  finite values were past ±65504 and got clamped to it. Float16Array does the
 *  rounding where the engine has it, f32BitsToF16Bits elsewhere. */
export function f32ArrayToF16Bits(src: Float32Array): { data: Uint16Array; clamped: number } {
  let clamped = 0;
  if (!hasFloat16Array()) {
    const f32Bits = new Uint32Array(src.buffer, src.byteOffset, src.length);
    const data = new Uint16Array(src.length);
    for (let i = 0; i < src.length; i++) {
      const bits = f32BitsToF16Bits(f32Bits[i]!);
      data[i] = bits;
      if ((bits & 0x7fff) === F16_MAX_BITS && Math.abs(src[i]!) > F16_MAX) clamped++;
    }
    return { data, clamped };
  }
  // Float16Array rounds to nearest even too. One pass over the few results at
  // or past the f16 max clamps a finite overflow to ±65504 instead of ±Inf
  // and makes every NaN quiet.
  const data = new Uint16Array(new Float16Array(src).buffer);
  for (let i = 0; i < data.length; i++) {
    const bits = data[i]!;
    const magnitude = bits & 0x7fff;
    if (magnitude < F16_MAX_BITS) continue;
    if (magnitude > F16_INF_BITS) {
      data[i] = (bits & 0x8000) | F16_NAN_BITS;
      continue;
    }
    const size = Math.abs(src[i]!);
    if (size <= F16_MAX || size === Infinity) continue;
    data[i] = (bits & 0x8000) | F16_MAX_BITS;
    clamped++;
  }
  return { data, clamped };
}

export function bf16ToF16Bits(src: Uint16Array): { data: Uint16Array; clamped: number } {
  return f32ArrayToF16Bits(bf16ToF32(src));
}

export function permuteConvTransposeF16(
  src: Uint16Array,
  cIn: number,
  cOut: number,
  k: number,
): Uint16Array {
  const kk = k * k;
  const dst = new Uint16Array(cIn * cOut * kk);
  for (let ci = 0; ci < cIn; ci++) {
    const srcBase = ci * cOut * kk;
    for (let co = 0; co < cOut; co++) {
      for (let t = 0; t < kk; t++) {
        dst[(co * kk + t) * cIn + ci] = src[srcBase + co * kk + t]!;
      }
    }
  }
  return dst;
}

/** An array of `src`'s type, `length` zeros long. */
function zerosLike(src: Float32Array | Uint16Array, length: number): Float32Array | Uint16Array {
  return src instanceof Uint16Array ? new Uint16Array(length) : new Float32Array(length);
}

/** A torch [cOut, cIn, kH, kW] conv weight, f32 values or f16 bits, as the
 *  hwc4 conv's mat4 tiles: tile (oB, iB, tap) at (oB·CI4 + iB)·kH·kW + tap,
 *  entry iL holding the output lanes for input lane iL. Channels past cOut
 *  and cIn are zero. */
export function packConvHwc4(
  src: Float32Array | Uint16Array,
  cOut: number,
  cIn: number,
  kH: number,
  kW: number,
): Float32Array | Uint16Array {
  const kk = kH * kW;
  const ob = Math.ceil(cOut / 4);
  const ib = Math.ceil(cIn / 4);
  const dst = zerosLike(src, ob * ib * kk * 16);
  for (let o = 0; o < cOut; o++) {
    for (let i = 0; i < cIn; i++) {
      for (let t = 0; t < kk; t++) {
        const tile = ((o >> 2) * ib + (i >> 2)) * kk + t;
        dst[tile * 16 + (i & 3) * 4 + (o & 3)] = src[(o * cIn + i) * kk + t]!;
      }
    }
  }
  return dst;
}

/** A torch [cOut, cIn, 1, 1] weight, f32 values or f16 bits, for the stride-1
 *  1×1 hwc4 conv: the same mat4 tiles as packConvHwc4, ordered input block
 *  first, tile (iB, oB) at iB·CO4 + oB, so neighbouring output blocks read
 *  neighbouring tiles. */
export function packConv1x1Hwc4(
  src: Float32Array | Uint16Array,
  cOut: number,
  cIn: number,
): Float32Array | Uint16Array {
  const ob = Math.ceil(cOut / 4);
  const ib = Math.ceil(cIn / 4);
  const dst = zerosLike(src, ob * ib * 16);
  for (let o = 0; o < cOut; o++) {
    for (let i = 0; i < cIn; i++) {
      dst[((i >> 2) * ob + (o >> 2)) * 16 + (i & 3) * 4 + (o & 3)] = src[o * cIn + i]!;
    }
  }
  return dst;
}

/** Rows of G for Winograd F(4×4, 3×3). */
const WINOGRAD_G = [
  [1 / 4, 0, 0],
  [-1 / 6, -1 / 6, -1 / 6],
  [-1 / 6, 1 / 6, -1 / 6],
  [1 / 24, 1 / 12, 1 / 6],
  [1 / 24, -1 / 12, 1 / 6],
  [0, 0, 1],
] as const;

/** A torch [cOut, cIn, 3, 3] f16 conv weight as the 36 Winograd planes
 *  G·g·Gᵀ, in the hwc4 conv's mat4 tiles: tile (k, iB, oB) at
 *  (k·CI4 + iB)·CO4 + oB, entry iL holding the output lanes for input lane iL. */
export function packConvWinogradF16(src: Uint16Array, cOut: number, cIn: number): Uint16Array {
  const ob = Math.ceil(cOut / 4);
  const ib = Math.ceil(cIn / 4);
  const dst = new Uint16Array(36 * ib * ob * 16);
  const gg = new Float64Array(18);
  for (let o = 0; o < cOut; o++) {
    for (let i = 0; i < cIn; i++) {
      const base = (o * cIn + i) * 9;
      // G·g, 6×3.
      for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 3; c++) {
          let s = 0;
          for (let t = 0; t < 3; t++)
            s += WINOGRAD_G[r]![t]! * f16BitsToF32(src[base + t * 3 + c]!);
          gg[r * 3 + c] = s;
        }
      }
      // (G·g)·Gᵀ, 6×6.
      for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 6; c++) {
          let s = 0;
          for (let t = 0; t < 3; t++) s += gg[r * 3 + t]! * WINOGRAD_G[c]![t]!;
          const tile = ((r * 6 + c) * ib + (i >> 2)) * ob + (o >> 2);
          dst[tile * 16 + (i & 3) * 4 + (o & 3)] = f32ToF16Bits(s);
        }
      }
    }
  }
  return dst;
}

/** A torch [c, 1, kH, kW] depthwise weight, f32 values or f16 bits, as one
 *  vec4 per (channel block, tap), at cB·kH·kW + tap. Channels past c are
 *  zero. */
export function packDwHwc4(
  src: Float32Array | Uint16Array,
  c: number,
  kH: number,
  kW: number,
): Float32Array | Uint16Array {
  const kk = kH * kW;
  const dst = zerosLike(src, Math.ceil(c / 4) * kk * 4);
  for (let ch = 0; ch < c; ch++) {
    for (let t = 0; t < kk; t++) {
      dst[((ch >> 2) * kk + t) * 4 + (ch & 3)] = src[ch * kk + t]!;
    }
  }
  return dst;
}
