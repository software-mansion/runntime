/** MoE expert matmuls on quantized weights in the checkpoint's layout, the
 *  one `runntime quantize` writes: the ints of [E·K, C] row-major with the
 *  input index in the row (x @ W[e]), `bits` per value, lowest bits first, so
 *  int8 bytes upload as the file has them. One scale covers `groupSize`
 *  consecutive columns of a row. The scales are f32 [E·C/groupSize, K], the
 *  file's [E·K, C/groupSize] with the group ahead of K, so the scales of 4
 *  consecutive weight rows are one vec4.
 *
 *  The routing comes straight from topk's packed output [T, 2·SLOTS]: expert
 *  ids, then gate weights.
 *
 *  moeUp reads gate_up_proj whole, C = 2N: glu in columns [0, N), lin in
 *  [N, 2N), bias [E, 2N]. It runs both projections and the clamped SwiGLU for
 *  every (token, slot) in one dispatch. moeDown, C = N, runs the output
 *  projection for every slot, mixes the slots by gate weight and adds the
 *  residual.
 *
 *  A workgroup computes UNITS groups of 4 output columns for one row. The
 *  units sit side by side in a subgroup, so its loads from a weight row are one
 *  contiguous run. K is split across K_LANES lanes, and a fixed tree in
 *  workgroup memory adds the lanes up. Sums in f32. */

import tgpu, { d, std } from 'typegpu';
import type { TgpuRoot } from 'typegpu';
import {
  type F32Buffer,
  type KernelHandle,
  makeHandle,
  MAX_WORKGROUPS_PER_DIM,
  type U32Buffer,
} from '../common.ts';
import { cachedBindGroup, cachedUniform } from '../../gpu/dispatchCache.ts';
import { clampedSwiglu } from '../activations.ts';
import { deqVec4 } from '../quantCommon.ts';

/** Experts per token: the k of the topk that feeds these kernels. */
export const MOE_SLOTS = 4;

/** Units per workgroup. A unit computes 4 output columns of one row; 32 of
 *  them read 128 contiguous bytes of an int8 weight row. */
const UNITS = 32;
/** Threads that split one unit's K between them. */
const K_LANES = 8;
/** Threads per workgroup. */
const WG = K_LANES * UNITS;

/** Steps of the tree that adds the K lanes: K_LANES/2 down to 1. */
const LANE_STRIDES = Array.from(
  { length: Math.log2(K_LANES) },
  (_, level) => K_LANES >> (level + 1),
);

const Dims = d.struct({ tokens: d.u32 });

const Config = d.struct({
  k: d.u32,
  n: d.u32,
  n4: d.u32, // n/4 — 4-column groups per output row
  k4count: d.u32, // k/4 — 4-row chunks per column
  bits: d.u32,
  rowWords: d.u32, // words per weight row: C·bits/32
  groupSize: d.u32,
  rowGroups: d.u32, // C/groupSize — scale groups per weight row
});
// Degenerate defaults, so an unconfigured pipeline fails a correctness check.
const config = tgpu.accessor(Config, {
  k: 0,
  n: 0,
  n4: 0,
  k4count: 0,
  bits: 0,
  rowWords: 0,
  groupSize: 1,
  rowGroups: 0,
});

const partialA = tgpu.workgroupVar(d.arrayOf(d.vec4f, WG));
const partialB = tgpu.workgroupVar(d.arrayOf(d.vec4f, WG));

/** Columns col to col + 3 of a weight row, as ints, from the word that holds
 *  them. */
const rowInts = (word: number, col: number) => {
  'use gpu';
  return deqVec4(word, (col * config.$.bits) % 32, config.$.bits);
};

/** Index of the word of weight row `row` that holds columns col to col + 3. */
const wordAt = (row: number, col: number) => {
  'use gpu';
  return row * config.$.rowWords + std.intdiv(col * config.$.bits, 32);
};

/** Index of the first vec4 of scales, over K, of column col of `expert`. */
const scalesAt = (expert: number, col: number) => {
  'use gpu';
  const C = config.$;
  return (expert * C.rowGroups + std.intdiv(col, C.groupSize)) * C.k4count;
};

/** Adds partialA (and partialB) over the K lanes of each unit, so lane 0
 *  holds the total. It has barriers: every thread must call it. */
const mergeLanes = (lid: number, lane: number, both: boolean) => {
  'use gpu';
  std.workgroupBarrier();
  for (const stride of tgpu.unroll(LANE_STRIDES)) {
    if (lane < stride) {
      partialA.$[lid] = partialA.$[lid]! + partialA.$[lid + stride * UNITS]!;
      if (both) {
        partialB.$[lid] = partialB.$[lid]! + partialB.$[lid + stride * UNITS]!;
      }
    }
    std.workgroupBarrier();
  }
};

// Float buffers are read as vec4: K and N are multiples of 4.
export const moeUpLayout = tgpu.bindGroupLayout({
  x: { storage: d.arrayOf(d.vec4f), access: 'readonly' }, // [T, K]
  route: { storage: d.arrayOf(d.f32), access: 'readonly' }, // [T, 2·SLOTS]
  w: { storage: d.arrayOf(d.u32), access: 'readonly' }, // [E·K, 2N]
  scales: { storage: d.arrayOf(d.vec4f), access: 'readonly' }, // [E·2N/groupSize, K]
  bias: { storage: d.arrayOf(d.vec4f), access: 'readonly' }, // [E, 2N]
  out: { storage: d.arrayOf(d.vec4f), access: 'mutable' }, // [T·SLOTS, N]
  dims: { uniform: Dims },
});

const moeUpKernel = tgpu.computeFn({
  in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
  workgroupSize: [WG],
})(({ wid, lid }) => {
  'use gpu';
  const C = config.$;
  const lane = std.intdiv(lid, UNITS);
  const unit = wid.x * UNITS + (lid % UNITS);
  const gluCol = unit * 4;
  const linCol = C.n + gluCol;
  // The grid is at most 65535 rows high; longer inputs loop.
  const rows = moeUpLayout.$.dims.tokens * MOE_SLOTS;
  for (let row = wid.y; row < rows; row += MAX_WORKGROUPS_PER_DIM) {
    const t = std.intdiv(row, MOE_SLOTS);
    const expert = d.u32(moeUpLayout.$.route[t * 2 * MOE_SLOTS + (row % MOE_SLOTS)]!);

    let glu = d.vec4f();
    let lin = d.vec4f();
    if (unit < C.n4) {
      const gluScales = scalesAt(expert, gluCol);
      const linScales = scalesAt(expert, linCol);
      for (let k4 = lane; k4 < C.k4count; k4 += K_LANES) {
        const x = moeUpLayout.$.x[t * C.k4count + k4]!;
        const xGlu = x * moeUpLayout.$.scales[gluScales + k4]!;
        const xLin = x * moeUpLayout.$.scales[linScales + k4]!;
        for (const r of tgpu.unroll(std.range(4))) {
          const wRow = expert * C.k + k4 * 4 + r;
          glu += rowInts(moeUpLayout.$.w[wordAt(wRow, gluCol)]!, gluCol) * xGlu[r]!;
          lin += rowInts(moeUpLayout.$.w[wordAt(wRow, linCol)]!, linCol) * xLin[r]!;
        }
      }
    }
    partialA.$[lid] = d.vec4f(glu);
    partialB.$[lid] = d.vec4f(lin);
    mergeLanes(lid, lane, true);

    if (lane === 0 && unit < C.n4) {
      const b = expert * 2 * C.n4 + unit;
      moeUpLayout.$.out[row * C.n4 + unit] = clampedSwiglu(
        partialA.$[lid]! + moeUpLayout.$.bias[b]!,
        partialB.$[lid]! + moeUpLayout.$.bias[b + C.n4]!,
      );
    }
  }
});

export const moeDownLayout = tgpu.bindGroupLayout({
  act: { storage: d.arrayOf(d.vec4f), access: 'readonly' }, // [T·SLOTS, K]
  route: { storage: d.arrayOf(d.f32), access: 'readonly' }, // [T, 2·SLOTS]
  w: { storage: d.arrayOf(d.u32), access: 'readonly' }, // [E·K, N]
  scales: { storage: d.arrayOf(d.vec4f), access: 'readonly' }, // [E·N/groupSize, K]
  bias: { storage: d.arrayOf(d.vec4f), access: 'readonly' }, // [E, N]
  residual: { storage: d.arrayOf(d.vec4f), access: 'readonly' }, // [T, N]
  out: { storage: d.arrayOf(d.vec4f), access: 'mutable' }, // [T, N]
  dims: { uniform: Dims },
});

const moeDownKernel = tgpu.computeFn({
  in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
  workgroupSize: [WG],
})(({ wid, lid }) => {
  'use gpu';
  const C = config.$;
  const lane = std.intdiv(lid, UNITS);
  const unit = wid.x * UNITS + (lid % UNITS);
  const col = unit * 4;
  // The grid is at most 65535 rows high; longer inputs loop.
  for (let t = wid.y; t < moeDownLayout.$.dims.tokens; t += MAX_WORKGROUPS_PER_DIM) {
    const r = t * 2 * MOE_SLOTS;

    let acc = d.vec4f();
    if (unit < C.n4) {
      for (const s of tgpu.unroll(std.range(MOE_SLOTS))) {
        const expert = d.u32(moeDownLayout.$.route[r + s]!);
        const gate = moeDownLayout.$.route[r + MOE_SLOTS + s]!;
        const scales = scalesAt(expert, col);
        const aRow = (t * MOE_SLOTS + s) * C.k4count;
        let dot = d.vec4f();
        for (let k4 = lane; k4 < C.k4count; k4 += K_LANES) {
          const a = moeDownLayout.$.act[aRow + k4]! * moeDownLayout.$.scales[scales + k4]!;
          for (const j of tgpu.unroll(std.range(4))) {
            const wRow = expert * C.k + k4 * 4 + j;
            dot += rowInts(moeDownLayout.$.w[wordAt(wRow, col)]!, col) * a[j]!;
          }
        }
        acc += dot * gate;
      }
    }
    partialA.$[lid] = d.vec4f(acc);
    mergeLanes(lid, lane, false);

    if (lane === 0 && unit < C.n4) {
      let sum = partialA.$[lid]! + moeDownLayout.$.residual[t * C.n4 + unit]!;
      for (const s of tgpu.unroll(std.range(MOE_SLOTS))) {
        const expert = d.u32(moeDownLayout.$.route[r + s]!);
        sum +=
          moeDownLayout.$.bias[expert * C.n4 + unit]! * moeDownLayout.$.route[r + MOE_SLOTS + s]!;
      }
      moeDownLayout.$.out[t * C.n4 + unit] = d.vec4f(sum);
    }
  }
});

/** Load-time shape of a routed expert matmul: [K] in, [N] out per row, over
 *  weight rows of `cols` columns: 2N for moeUp, N for moeDown. */
export interface MoeQuantCfg {
  k: number;
  n: number;
  cols: number;
  bits: number;
  groupSize: number;
}

const unitGroups = (n: number) => Math.ceil(n / 4 / UNITS);

const withConfig = (root: TgpuRoot, cfg: MoeQuantCfg) =>
  root.with(config, {
    k: cfg.k,
    n: cfg.n,
    n4: cfg.n / 4,
    k4count: cfg.k / 4,
    bits: cfg.bits,
    rowWords: (cfg.cols * cfg.bits) / 32,
    groupSize: cfg.groupSize,
    rowGroups: cfg.cols / cfg.groupSize,
  });

export function createMoeUpPipeline(root: TgpuRoot, cfg: MoeQuantCfg) {
  return withConfig(root, cfg).createComputePipeline({ compute: moeUpKernel });
}

export function createMoeDownPipeline(root: TgpuRoot, cfg: MoeQuantCfg) {
  return withConfig(root, cfg).createComputePipeline({ compute: moeDownKernel });
}

export function moeUpHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createMoeUpPipeline>,
  args: { tokens: number; n: number },
  buffers: {
    x: F32Buffer;
    route: F32Buffer;
    w: U32Buffer;
    scales: F32Buffer;
    bias: F32Buffer;
    out: F32Buffer;
  },
): KernelHandle {
  const dims = cachedUniform(root, Dims, { tokens: args.tokens });
  const bindGroup = cachedBindGroup(root, moeUpLayout, { ...buffers, dims });
  return makeHandle(pipeline, 'moeUp', bindGroup, [
    unitGroups(args.n),
    Math.min(args.tokens * MOE_SLOTS, MAX_WORKGROUPS_PER_DIM),
  ]);
}

export function moeDownHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createMoeDownPipeline>,
  args: { tokens: number; n: number },
  buffers: {
    act: F32Buffer;
    route: F32Buffer;
    w: U32Buffer;
    scales: F32Buffer;
    bias: F32Buffer;
    residual: F32Buffer;
    out: F32Buffer;
  },
): KernelHandle {
  const dims = cachedUniform(root, Dims, { tokens: args.tokens });
  const bindGroup = cachedBindGroup(root, moeDownLayout, { ...buffers, dims });
  return makeHandle(pipeline, 'moeDown', bindGroup, [
    unitGroups(args.n),
    Math.min(args.tokens, MAX_WORKGROUPS_PER_DIM),
  ]);
}
