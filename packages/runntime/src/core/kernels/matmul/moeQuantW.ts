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
 *  [N, 2N), bias [E, 2N]. It writes both projections of every (token, slot),
 *  before the activation. moeDown, C = N, applies the clamped SwiGLU to them as
 *  it reads them, runs the output projection for every slot, mixes the slots
 *  by gate weight and adds the residual.
 *
 *  A workgroup computes UNITS groups of 4 output columns for one row. The
 *  units sit side by side in a subgroup, so its loads from a weight row are one
 *  contiguous run. K is split across K_LANES lanes, and a fixed tree in
 *  workgroup memory adds the lanes up. Sums in f32.
 *
 *  The rows in flight at once decide how many experts the cache has to hold,
 *  and a row's workgroups run side by side. glu and lin get workgroups of their
 *  own, twice the workgroups per row and half the rows in flight, so the
 *  SwiGLU, which needs both, waits for moeDown. */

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
  n4: d.u32, // n/4 — 4-column groups per output row
  k4count: d.u32, // k/4 — 4-row chunks per column
  bits: d.u32,
  rowWords: d.u32, // words per weight row: n·bits/32
  groupSize: d.u32,
  rowGroups: d.u32, // n/groupSize — scale groups per weight row
});
// Degenerate defaults, so an unconfigured pipeline fails a correctness check.
const config = tgpu.accessor(Config, {
  k: 0,
  n4: 0,
  k4count: 0,
  bits: 0,
  rowWords: 0,
  groupSize: 1,
  rowGroups: 0,
});

const partial = tgpu.workgroupVar(d.arrayOf(d.vec4f, WG));
/** moeDown's activations of one slot, times its gate, for WG chunks of K. */
const activated = tgpu.workgroupVar(d.arrayOf(d.vec4f, WG));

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

/** Adds partial over the K lanes of each unit, so lane 0 holds the total.
 *  It has barriers: every thread must call it. */
const mergeLanes = (lid: number, lane: number) => {
  'use gpu';
  std.workgroupBarrier();
  for (const stride of tgpu.unroll(LANE_STRIDES)) {
    if (lane < stride) {
      partial.$[lid] = partial.$[lid]! + partial.$[lid + stride * UNITS]!;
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
  out: { storage: d.arrayOf(d.vec4f), access: 'mutable' }, // [T·SLOTS, 2N]
  dims: { uniform: Dims },
});

// Runs with n = 2N: a unit is 4 columns of glu or of lin.
const moeUpKernel = tgpu.computeFn({
  in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationIndex },
  workgroupSize: [WG],
})(({ wid, lid }) => {
  'use gpu';
  const C = config.$;
  const lane = std.intdiv(lid, UNITS);
  const unit = wid.x * UNITS + (lid % UNITS);
  const col = unit * 4;
  // The grid is at most 65535 rows high; longer inputs loop.
  const rows = moeUpLayout.$.dims.tokens * MOE_SLOTS;
  for (let row = wid.y; row < rows; row += MAX_WORKGROUPS_PER_DIM) {
    const t = std.intdiv(row, MOE_SLOTS);
    const expert = d.u32(moeUpLayout.$.route[t * 2 * MOE_SLOTS + (row % MOE_SLOTS)]!);

    let acc = d.vec4f();
    if (unit < C.n4) {
      const scales = scalesAt(expert, col);
      for (let k4 = lane; k4 < C.k4count; k4 += K_LANES) {
        const x = moeUpLayout.$.x[t * C.k4count + k4]! * moeUpLayout.$.scales[scales + k4]!;
        for (const r of tgpu.unroll(std.range(4))) {
          const wRow = expert * C.k + k4 * 4 + r;
          acc += rowInts(moeUpLayout.$.w[wordAt(wRow, col)]!, col) * x[r]!;
        }
      }
    }
    partial.$[lid] = d.vec4f(acc);
    mergeLanes(lid, lane);

    if (lane === 0 && unit < C.n4) {
      moeUpLayout.$.out[row * C.n4 + unit] =
        partial.$[lid]! + moeUpLayout.$.bias[expert * C.n4 + unit]!;
    }
  }
});

export const moeDownLayout = tgpu.bindGroupLayout({
  act: { storage: d.arrayOf(d.vec4f), access: 'readonly' }, // [T·SLOTS, 2K]: glu, lin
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
    for (const s of tgpu.unroll(std.range(MOE_SLOTS))) {
      const expert = d.u32(moeDownLayout.$.route[r + s]!);
      const gate = moeDownLayout.$.route[r + MOE_SLOTS + s]!;
      const scales = scalesAt(expert, col);
      const glu = (t * MOE_SLOTS + s) * 2 * C.k4count;
      // The workgroup activates WG chunks of 4 inputs at a time, each once.
      for (let base = d.u32(0); base < C.k4count; base += WG) {
        std.workgroupBarrier();
        if (base + lid < C.k4count) {
          const g = glu + base + lid;
          activated.$[lid] =
            clampedSwiglu(moeDownLayout.$.act[g]!, moeDownLayout.$.act[g + C.k4count]!) * gate;
        }
        std.workgroupBarrier();
        if (unit < C.n4) {
          const end = std.min(base + WG, C.k4count);
          for (let k4 = base + lane; k4 < end; k4 += K_LANES) {
            const a = activated.$[k4 - base]! * moeDownLayout.$.scales[scales + k4]!;
            for (const j of tgpu.unroll(std.range(4))) {
              const wRow = expert * C.k + k4 * 4 + j;
              acc += rowInts(moeDownLayout.$.w[wordAt(wRow, col)]!, col) * a[j]!;
            }
          }
        }
      }
    }
    partial.$[lid] = d.vec4f(acc);
    mergeLanes(lid, lane);

    if (lane === 0 && unit < C.n4) {
      let sum = partial.$[lid]! + moeDownLayout.$.residual[t * C.n4 + unit]!;
      for (const s of tgpu.unroll(std.range(MOE_SLOTS))) {
        const expert = d.u32(moeDownLayout.$.route[r + s]!);
        sum +=
          moeDownLayout.$.bias[expert * C.n4 + unit]! * moeDownLayout.$.route[r + MOE_SLOTS + s]!;
      }
      moeDownLayout.$.out[t * C.n4 + unit] = d.vec4f(sum);
    }
  }
});

/** Load-time shape of a routed expert matmul: [K] in, [n] out per row, n the
 *  weight's columns: 2N for moeUp, N for moeDown. */
export interface MoeQuantCfg {
  k: number;
  n: number;
  bits: number;
  groupSize: number;
}

const unitGroups = (n: number) => Math.ceil(n / 4 / UNITS);

const withConfig = (root: TgpuRoot, cfg: MoeQuantCfg) =>
  root.with(config, {
    k: cfg.k,
    n4: cfg.n / 4,
    k4count: cfg.k / 4,
    bits: cfg.bits,
    rowWords: (cfg.n * cfg.bits) / 32,
    groupSize: cfg.groupSize,
    rowGroups: cfg.n / cfg.groupSize,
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
