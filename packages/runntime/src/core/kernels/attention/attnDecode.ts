import tgpu, { d, std } from 'typegpu';
import type { TgpuRoot } from 'typegpu';
import { cachedBindGroup, cachedUniform } from '../../gpu/dispatchCache.ts';
import {
  type F32Buffer,
  f32Filler,
  flatWorkgroupId,
  type FloatBuffer,
  type KernelHandle,
  makeHandle,
} from '../common.ts';
import { type Elem, F32_ELEM } from '../elem.ts';

/** Attention for one query row: the same banded GQA SDPA as attn.ts,
 *  parallelized for decode.
 *
 *  A workgroup takes one head's keys THREADS at a time, a round. Each
 *  thread scores one key, then the threads share the sums of the output
 *  columns over the round's values. Rounds chain as an online softmax.
 *  Only the summation order differs from attn.ts, so results are close,
 *  not bitwise equal.
 *
 *  One workgroup per head writes the output while the query sees up to
 *  ATTN_DECODE_CHUNK keys. Past that the executor splits the keys over up
 *  to ATTN_DECODE_MAX_CHUNKS workgroups per head, which write unnormalized
 *  partials for a merge dispatch. Split pairs of a submit share one
 *  `partials` buffer, which is safe because dispatches run in encode order. */

const NEG_SEED = -1e30;
/** Threads of a workgroup, and keys of a round. */
const THREADS = 256;
/** Output columns a thread sums: one vec4. */
const COLUMNS = 4;

/** Keys a query sees past which the executor splits them. */
export const ATTN_DECODE_CHUNK = 256;
/** Most workgroups a head's keys split over. */
export const ATTN_DECODE_MAX_CHUNKS = 8;

const Dims = d.struct({ kvLen: d.u32, qPosOffset: d.u32, chunks: d.u32, scale: d.f32 });

export interface AttnDecodeCfg {
  qHeads: number;
  kvHeads: number;
  headDim: number;
  windowLeft: number;
  windowRight: number;
  hasSinks: number; // 0 | 1 — selects the softmax seed
}

const makeScanLayout = (elem: Elem, split: boolean) =>
  tgpu.bindGroupLayout({
    q: { storage: d.arrayOf(elem.scalar), access: 'readonly' }, // [1, qHeads·headDim]
    k: { storage: d.arrayOf(elem.scalar), access: 'readonly' }, // [kvLen, kvHeads·headDim]
    v: { storage: d.arrayOf(elem.scalar), access: 'readonly' }, // [kvLen, kvHeads·headDim]
    sinks: { storage: d.arrayOf(d.f32), access: 'readonly' }, // [qHeads], natural-log logits; dead when hasSinks=0
    // [1, qHeads·headDim], or as partials [(h·MAX_CHUNKS + chunk)·(2 + headDim)] in f32
    out: { storage: d.arrayOf(split ? d.f32 : elem.scalar), access: 'mutable' },
    dims: { uniform: Dims },
  });

const scanLayouts = new Map<string, ReturnType<typeof makeScanLayout>>();
function scanLayoutFor(elem: Elem, split: boolean): ReturnType<typeof makeScanLayout> {
  const key = `${elem.key}:${split}`;
  let l = scanLayouts.get(key);
  if (!l) {
    l = makeScanLayout(elem, split);
    scanLayouts.set(key, l);
  }
  return l;
}

const roundScores = tgpu.workgroupVar(d.arrayOf(d.f32, THREADS));
const roundWeights = tgpu.workgroupVar(d.arrayOf(d.f32, THREADS));
/** A round's sums of four columns over a slice of its keys, per thread. */
const roundSums = tgpu.workgroupVar(d.arrayOf(d.vec4f, THREADS));

/** One workgroup per (head, chunk). With `split` it writes the chunk's max,
 *  sum and unnormalized columns, else the head's output. */
function makeAttnDecodeScanKernel(cfg: AttnDecodeCfg, elem: Elem, split: boolean) {
  const layout = scanLayoutFor(elem, split);
  const storeScalar = split ? d.f32 : elem.scalar;
  const { qHeads, kvHeads, headDim: hd, windowLeft, windowRight, hasSinks } = cfg;
  const group = Math.floor(qHeads / kvHeads);
  const kvWidth = kvHeads * hd;
  // Thread t sums the four columns of group t % groups over every
  // `slices`-th key of a round, and the first `groups` threads add the
  // slices up.
  const groups = Math.ceil(hd / COLUMNS);
  const slices = Math.floor(THREADS / groups);
  return tgpu.computeFn({
    in: { wid: d.builtin.workgroupId, lid: d.builtin.localInvocationId },
    workgroupSize: [THREADS],
  })(({ wid, lid }) => {
    'use gpu';
    const D = layout.$.dims;
    const tid = lid.x;
    const slot = flatWorkgroupId(wid);
    const chunk = slot % D.chunks;
    const h = std.intdiv(slot, D.chunks);
    const kvBase = std.intdiv(h, group) * hd;
    const qBase = h * hd;

    // The band, sliced into `chunks` even pieces; max avoids u32 underflow.
    const lo = std.max(D.qPosOffset, d.u32(windowLeft)) - windowLeft;
    const end = std.min(D.qPosOffset + windowRight, D.kvLen - 1);
    const band = end + 1 - std.min(lo, end + 1); // 0 when the band is empty
    // A floor of 1 keeps `myLo + chunkLen − 1` from wrapping.
    const chunkLen = std.max(std.intdiv(band + D.chunks - 1, D.chunks), 1);
    const myLo = lo + chunk * chunkLen;
    const myEnd = std.min(myLo + chunkLen - 1, end);

    // The sink term seeds the first chunk.
    let M = d.f32(NEG_SEED);
    let L = d.f32(0);
    if (hasSinks > 0) {
      if (chunk === 0) {
        M = layout.$.sinks[h]!;
        L = d.f32(1);
      }
    }
    let acc = d.vec4f();
    const col = (tid % groups) * COLUMNS;

    // The bounds are uniform in the workgroup, so the barriers are too.
    for (let first = myLo; first <= myEnd; first += THREADS) {
      const j = first + tid;
      let score = d.f32(NEG_SEED);
      if (j <= myEnd) {
        const kBase = j * kvWidth + kvBase;
        score = d.f32(0);
        for (const kk of std.range(hd)) {
          score += d.f32(layout.$.q[qBase + kk]!) * d.f32(layout.$.k[kBase + kk]!);
        }
        score *= D.scale;
      }
      roundScores.$[tid] = score;
      std.workgroupBarrier();
      let top = M;
      for (const i of std.range(THREADS)) {
        top = std.max(top, roundScores.$[i]!);
      }
      // Rescales what the earlier rounds summed to this round's max.
      const carry = std.exp(M - top);
      roundWeights.$[tid] = std.select(0, std.exp(score - top), j <= myEnd);
      std.workgroupBarrier();
      let sum = d.f32(0);
      for (const i of std.range(THREADS)) {
        sum += roundWeights.$[i]!;
      }
      L = L * carry + sum;
      M = top;

      // When headDim is not a multiple of four, the last group reads past
      // the head; those lanes are never written.
      const count = std.min(myEnd + 1 - first, THREADS);
      let part = d.vec4f();
      if (tid < slices * groups) {
        for (let r = std.intdiv(tid, groups); r < count; r += slices) {
          const vBase = (first + r) * kvWidth + kvBase + col;
          part +=
            roundWeights.$[r]! *
            d.vec4f(
              d.f32(layout.$.v[vBase]!),
              d.f32(layout.$.v[vBase + 1]!),
              d.f32(layout.$.v[vBase + 2]!),
              d.f32(layout.$.v[vBase + 3]!),
            );
        }
      }
      roundSums.$[tid] = d.vec4f(part);
      std.workgroupBarrier();
      if (tid < groups) {
        let whole = d.vec4f();
        for (const sl of std.range(slices)) {
          whole += roundSums.$[tid + sl * groups]!;
        }
        acc = acc * carry + whole;
      }
    }

    // Empty band: L = 0, so the row is zeros.
    let norm = std.select(0, 1 / L, L > 0);
    let oBase = qBase;
    if (split) {
      norm = d.f32(1);
      oBase = (h * ATTN_DECODE_MAX_CHUNKS + chunk) * (2 + hd) + 2;
      if (tid === 0) {
        layout.$.out[oBase - 2] = storeScalar(M);
        layout.$.out[oBase - 1] = storeScalar(L);
      }
    }
    if (tid < groups) {
      for (const i of tgpu.unroll(std.range(COLUMNS))) {
        if (col + i < hd) {
          layout.$.out[oBase + col + i] = storeScalar(acc[i]! * norm);
        }
      }
    }
  });
}

const MergeDims = d.struct({ chunks: d.u32 });

const makeMergeLayout = (elem: Elem) =>
  tgpu.bindGroupLayout({
    partials: { storage: d.arrayOf(d.f32), access: 'readonly' },
    out: { storage: d.arrayOf(elem.scalar), access: 'mutable' }, // [1, qHeads·headDim]
    dims: { uniform: MergeDims },
  });

const mergeLayouts = new Map<string, ReturnType<typeof makeMergeLayout>>();
function mergeLayoutFor(elem: Elem): ReturnType<typeof makeMergeLayout> {
  let l = mergeLayouts.get(elem.key);
  if (!l) {
    l = makeMergeLayout(elem);
    mergeLayouts.set(elem.key, l);
  }
  return l;
}

/** One thread per output element. */
function makeAttnDecodeMergeKernel(cfg: AttnDecodeCfg, elem: Elem) {
  const layout = mergeLayoutFor(elem);
  const storeScalar = elem.scalar;
  const { qHeads, headDim: hd } = cfg;
  const stride = 2 + hd;
  return tgpu.computeFn({
    in: { gid: d.builtin.globalInvocationId },
    workgroupSize: [THREADS],
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= qHeads * hd) {
      return;
    }
    const h = std.intdiv(gid.x, hd);
    const col = gid.x % hd;
    const chunks = layout.$.dims.chunks;
    const base = h * ATTN_DECODE_MAX_CHUNKS * stride;

    let M = d.f32(NEG_SEED);
    for (let c = d.u32(0); c < chunks; c++) {
      M = std.max(M, layout.$.partials[base + c * stride]!);
    }
    let L = d.f32(0);
    let sum = d.f32(0);
    for (let c = d.u32(0); c < chunks; c++) {
      const rescale = std.exp(layout.$.partials[base + c * stride]! - M);
      L += layout.$.partials[base + c * stride + 1]! * rescale;
      sum += layout.$.partials[base + c * stride + 2 + col]! * rescale;
    }
    layout.$.out[gid.x] = storeScalar(sum * std.select(0, 1 / L, L > 0));
  });
}

export function createAttnDecodePipeline(
  root: TgpuRoot,
  cfg: AttnDecodeCfg,
  elem: Elem = F32_ELEM,
) {
  return root.createComputePipeline({ compute: makeAttnDecodeScanKernel(cfg, elem, false) });
}

export function createAttnDecodeSplitPipeline(
  root: TgpuRoot,
  cfg: AttnDecodeCfg,
  elem: Elem = F32_ELEM,
) {
  return root.createComputePipeline({ compute: makeAttnDecodeScanKernel(cfg, elem, true) });
}

export function createAttnDecodeMergePipeline(
  root: TgpuRoot,
  cfg: AttnDecodeCfg,
  elem: Elem = F32_ELEM,
) {
  return root.createComputePipeline({ compute: makeAttnDecodeMergeKernel(cfg, elem) });
}

interface ScanArgs {
  kvLen: number;
  qPosOffset: number;
  qHeads: number;
  scale: number;
}

interface ScanBuffers {
  q: FloatBuffer;
  k: FloatBuffer;
  v: FloatBuffer;
  out: FloatBuffer;
  sinks?: F32Buffer;
  dummyF32?: F32Buffer;
}

function scanHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createAttnDecodePipeline>,
  args: ScanArgs & { chunks: number },
  buffers: ScanBuffers,
  elem: Elem,
  split: boolean,
): KernelHandle {
  const dims = cachedUniform(root, Dims, {
    kvLen: args.kvLen,
    qPosOffset: args.qPosOffset,
    chunks: args.chunks,
    scale: args.scale,
  });
  const bindGroup = cachedBindGroup(root, scanLayoutFor(elem, split), {
    q: buffers.q,
    k: buffers.k,
    v: buffers.v,
    out: buffers.out,
    sinks: buffers.sinks ?? f32Filler(buffers, elem),
    dims,
  });
  const name = split ? 'attnDecodeSplit' : 'attnDecode';
  return makeHandle(pipeline, name, bindGroup, args.qHeads * args.chunks);
}

export function attnDecodeHandle(
  root: TgpuRoot,
  pipeline: ReturnType<typeof createAttnDecodePipeline>,
  args: ScanArgs,
  buffers: ScanBuffers,
  elem: Elem = F32_ELEM,
): KernelHandle {
  return scanHandle(root, pipeline, { ...args, chunks: 1 }, buffers, elem, false);
}

export function attnDecodeSplitHandles(
  root: TgpuRoot,
  partialPipeline: ReturnType<typeof createAttnDecodeSplitPipeline>,
  mergePipeline: ReturnType<typeof createAttnDecodeMergePipeline>,
  args: ScanArgs & { headDim: number; chunks: number },
  buffers: ScanBuffers & { partials: F32Buffer },
  elem: Elem = F32_ELEM,
): [KernelHandle, KernelHandle] {
  const mergeBind = cachedBindGroup(root, mergeLayoutFor(elem), {
    partials: buffers.partials,
    out: buffers.out,
    dims: cachedUniform(root, MergeDims, { chunks: args.chunks }),
  });
  return [
    scanHandle(root, partialPipeline, args, { ...buffers, out: buffers.partials }, elem, true),
    makeHandle(
      mergePipeline,
      'attnDecodeMerge',
      mergeBind,
      Math.ceil((args.qHeads * args.headDim) / THREADS),
    ),
  ];
}
