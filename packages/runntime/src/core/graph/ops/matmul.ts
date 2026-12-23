/** Matrix multiplies: matmul over every weight storage, the expert-indexed
 *  matmulGather, and the fused gemv+argmax argmaxDot. */

import { pending, Value } from '../value.ts';
import { MOE_SLOTS } from '../../kernels/matmul/moeQuantW.ts';
import {
  MATMUL_QUANT_TILED_BK,
  matmulQuantTiledEligible,
} from '../../kernels/matmul/matmulQuantTiled.ts';
import { ACT_CODE, FLOAT_DTYPES, want2d, wantQuantW, type SlotAct } from './shared.ts';

/** Options for matmul. `bias` and `addend` are fused epilogue adds; on a
 *  quantW weight they need the whole weight, no baseRow or scaleBase view.
 *  `baseRow` views into a taller weight without copying, so MoE experts stay
 *  views into one fused tensor. */
export interface MatmulOpts {
  bias?: Value;
  addend?: Value;
  /** Applied to a·b + bias, before any addend, in the same dispatch. */
  activation?: SlotAct;
  baseRow?: number;
  scales?: Value;
  scaleBase?: number;
  bits?: 8 | 4;
  groupSize?: number;
}

/** 2D matrix multiply, a [M,K] × b [K,N] to [M,N]. One name for every weight
 *  storage; b's dtype picks the kernel.
 *
 *  b takes the fused bias, activation and addend epilogue. quantW b is
 *  dequantized with `scales`, needs bits and groupSize, and takes the
 *  epilogue only as a whole weight. */
export function matmul(a: Value, b: Value, opts: MatmulOpts = {}): Value {
  if (b.shape.dtype === 'quantW') {
    const { scales, bits, groupSize } = opts;
    if (!scales || !bits || !groupSize) {
      throw new Error('matmul: quantW weights need scales, bits and groupSize');
    }
    return matmulQuantW(a, b, scales, {
      baseRow: opts.baseRow ?? 0,
      scaleBase: opts.scaleBase ?? 0,
      bits,
      groupSize,
      bias: opts.bias,
      addend: opts.addend,
      activation: opts.activation,
    });
  }
  if (opts.scales || opts.bits || opts.groupSize) {
    throw new Error('matmul: scales/bits/groupSize apply to quantW weights only');
  }
  const ad = a.shape.dims;
  const bd = b.shape.dims;
  if (!ad || ad.length !== 2 || !bd || bd.length !== 2) {
    throw new Error('matmul: both inputs must be 2D matrices (use matrix())');
  }
  // The kernel binds one element type for every buffer it touches.
  if (a.shape.dtype !== b.shape.dtype || (a.shape.dtype !== 'f32' && a.shape.dtype !== 'f16')) {
    throw new Error(
      `matmul: both inputs must be f32 or both f16, got ${a.shape.dtype} and ${b.shape.dtype}`,
    );
  }
  const dtype = a.shape.dtype;
  const [m, k] = ad;
  const [rows, n] = bd;
  // With baseRow, b is a taller fused tensor and the view is K rows of it.
  const baseRow = opts.baseRow ?? 0;
  if (!Number.isInteger(baseRow) || baseRow < 0 || baseRow + k! > rows!) {
    throw new Error(
      `matmul: bad baseRow ${baseRow} — need integer >= 0 with baseRow+K (${k}) <= rows (${rows})`,
    );
  }
  if (opts.baseRow === undefined && k !== rows) {
    throw new Error(`matmul: inner dims disagree — a=[${m},${k}] b=[${rows},${n}]`);
  }
  const { bias, addend } = opts;
  if (bias && (bias.shape.dtype !== dtype || bias.shape.elems !== n)) {
    throw new Error(
      `matmul: bias must be ${dtype} [N] = ${n} elems, got (${bias.shape.elems},${bias.shape.dtype})`,
    );
  }
  if (addend && (addend.shape.dtype !== dtype || addend.shape.elems !== m! * n!)) {
    throw new Error(
      `matmul: addend must be ${dtype} [M,N] = ${m! * n!} elems, got (${addend.shape.elems},${addend.shape.dtype})`,
    );
  }
  const inputs = [a, b, ...(bias ? [bias] : []), ...(addend ? [addend] : [])];
  return pending({ elems: m! * n!, dtype, dims: [m!, n!] }, 'matmul', inputs, undefined, [
    bias ? 1 : 0,
    addend ? 1 : 0,
    opts.activation ? ACT_CODE[opts.activation] : 0,
    baseRow,
    opts.baseRow === undefined ? 0 : 1,
  ]);
}

/** matmul's quantW path. The result takes a's dtype. An f16 a, a bias, an
 *  addend or an activation need the whole weight (baseRow and scaleBase 0)
 *  and a shape the tiled kernel supports, since large inputs take it. */
function matmulQuantW(
  a: Value,
  w: Value,
  scales: Value,
  opts: {
    baseRow: number;
    scaleBase: number;
    bits: 8 | 4;
    groupSize: number;
    bias?: Value;
    addend?: Value;
    activation?: SlotAct;
  },
): Value {
  const [m, k, dtype] = want2d('matmul', a, FLOAT_DTYPES);
  const { baseRow, scaleBase, bits, groupSize } = opts;
  const [r, n] = wantQuantW('matmul', w, scales, bits);
  if (groupSize <= 0 || k % groupSize !== 0)
    throw new Error(`matmul: groupSize ${groupSize} must divide K ${k}`);
  if (k % 4 !== 0 || groupSize % 4 !== 0) {
    throw new Error(
      `matmul: K ${k} and groupSize ${groupSize} must be multiples of 4 (blocked-unit tiles)`,
    );
  }
  if (!Number.isInteger(baseRow) || baseRow < 0 || baseRow + k > r) {
    throw new Error(`matmul: bad baseRow ${baseRow} — need >= 0 with baseRow+K (${k}) <= R (${r})`);
  }
  if (baseRow % k !== 0) {
    throw new Error(
      `matmul: baseRow ${baseRow} must be K-aligned (${k}) — blocked-unit tiles are expert-granular`,
    );
  }
  if (!Number.isInteger(scaleBase) || scaleBase < 0)
    throw new Error(`matmul: bad scaleBase ${scaleBase}`);
  if (scaleBase % 4 !== 0) {
    throw new Error(
      `matmul: scaleBase ${scaleBase} must be a multiple of 4 — scales are read as vec4`,
    );
  }
  const { bias, addend, activation } = opts;
  const whole = baseRow === 0 && scaleBase === 0 && r === k;
  if (whole && scales.shape.elems !== (k / groupSize) * n) {
    throw new Error(`matmul: scales must be f32 [K/groupSize, N] = [${k / groupSize}, ${n}]`);
  }
  if (dtype === 'f16' || bias || addend || activation) {
    if (!whole) {
      throw new Error(
        'matmul: an f16 input or an epilogue on a quantW weight needs the whole weight',
      );
    }
    if (!matmulQuantTiledEligible(k, n, groupSize)) {
      throw new Error(
        `matmul: an f16 input or an epilogue on a quantW weight needs K a multiple of ${MATMUL_QUANT_TILED_BK} and N and groupSize multiples of 4, got K ${k}, N ${n}, groupSize ${groupSize}`,
      );
    }
  }
  if (bias && (bias.shape.dtype !== dtype || bias.shape.elems !== n)) {
    throw new Error(`matmul: bias must be ${dtype} [N] = ${n} elems`);
  }
  if (addend && (addend.shape.dtype !== dtype || addend.shape.elems !== m * n)) {
    throw new Error(`matmul: addend must be ${dtype} [M,N] = ${m * n} elems`);
  }
  return pending(
    { elems: m * n, dtype, dims: [m, n] },
    'matmulQuantW',
    [a, w, scales, ...(bias ? [bias] : []), ...(addend ? [addend] : [])],
    undefined,
    [
      baseRow,
      scaleBase,
      bits,
      groupSize,
      bias ? 1 : 0,
      addend ? 1 : 0,
      activation ? ACT_CODE[activation] : 0,
    ],
  );
}

/** Indexed matmul plus bias: out[i] = a[i] · W[e_i] + bias[e_i], with e_i
 *  looked up per row, so routing stays on the GPU with no readback. MLX calls
 *  this gather_qmm.
 *
 *  a, the fused w [E·K, N] and bias share one float dtype. expertIdx holds
 *  row numbers, so it stays f32 whatever the model is. N must be divisible
 *  by 4. */
export function matmulGather(a: Value, w: Value, expertIdx: Value, opts: { bias: Value }): Value {
  const [m, k, dtype] = want2d('matmulGather', a, FLOAT_DTYPES);
  const [r, n, wDtype] = want2d('matmulGather.w', w, FLOAT_DTYPES);
  if (wDtype !== dtype) {
    throw new Error(`matmulGather: w is ${wDtype} but a is ${dtype}`);
  }
  if (n % 4 !== 0) throw new Error(`matmulGather: n ${n} must be divisible by 4`);
  if (r % k !== 0) throw new Error(`matmulGather: w rows ${r} not a multiple of K ${k}`);
  if (opts.bias.shape.dtype !== dtype) {
    throw new Error(`matmulGather: bias must be ${dtype}, got ${opts.bias.shape.dtype}`);
  }
  if (expertIdx.shape.dtype !== 'f32' || expertIdx.shape.elems !== m) {
    throw new Error(
      `matmulGather: expertIdx must be f32 with ${m} elems, got ${expertIdx.shape.elems}`,
    );
  }
  return pending({ elems: m * n, dtype, dims: [m, n] }, 'matmulGather', [
    a,
    w,
    opts.bias,
    expertIdx,
  ]);
}

/** One routed layer's weights for all E experts, in the layout a checkpoint
 *  quantized by `runntime quantize` holds them. w is the ints of [E·K, C] as
 *  quantW words: row-major with the input index in the row (x @ W[e]), `bits`
 *  per value, lowest bits first, so int8 bytes are the words as stored. One
 *  scale covers `groupSize` consecutive columns of a row: scales is f32
 *  [E·C/groupSize, K], the file's [E·K, C/groupSize] with the group ahead of
 *  K. bias is f32 [E, C]. */
export interface QuantExpertWeight {
  w: Value;
  scales: Value;
  bias: Value;
}

/** MoE input projections for top-4 routing, before the activation. route is
 *  topk's [T, 8]: 4 expert ids, then 4 gate weights. gateUp holds both
 *  projections side by side, C = 2N: glu in columns [0, N), lin in [N, 2N).
 *  For token t and slot s with expert e, row t·4 + s of the [T·4, 2N] result
 *  is x[t]·gateUp.w[e] + gateUp.bias[e]. moeDown applies the clamped SwiGLU. */
export function moeUp(
  x: Value,
  route: Value,
  gateUp: QuantExpertWeight,
  opts: { bits: 8 | 4; groupSize: number },
): Value {
  const [t, k] = want2d('moeUp', x, ['f32']);
  const cols = checkExpertWeight('moeUp', gateUp, k, route, t, opts);
  if (cols % 8 !== 0)
    throw new Error(`moeUp: the weight's ${cols} columns must be 2N, N a multiple of 4`);
  return pending(
    { elems: t * MOE_SLOTS * cols, dtype: 'f32', dims: [t * MOE_SLOTS, cols] },
    'moeUp',
    [x, route, gateUp.w, gateUp.scales, gateUp.bias],
    undefined,
    [opts.bits, opts.groupSize],
  );
}

/** MoE output projection on moeUp's [T·4, 2K] result. Applies the clamped
 *  SwiGLU, act = swiglu(glu, lin) of its two halves, mixes the 4 slots by
 *  gate weight and adds the residual:
 *  out[t] = residual[t] + Σ_s gate_s·(act[t·4 + s]·w[e_s] + bias[e_s]).
 *  down has C = N columns; out is [T, N]. */
export function moeDown(
  gluLin: Value,
  route: Value,
  down: QuantExpertWeight,
  residual: Value,
  opts: { bits: 8 | 4; groupSize: number },
): Value {
  const [rows, width] = want2d('moeDown', gluLin, ['f32']);
  if (rows % MOE_SLOTS !== 0) {
    throw new Error(`moeDown: gluLin rows ${rows} must be a multiple of ${MOE_SLOTS}`);
  }
  const t = rows / MOE_SLOTS;
  const n = checkExpertWeight('moeDown', down, width / 2, route, t, opts);
  if (residual.shape.dtype !== 'f32' || residual.shape.elems !== t * n) {
    throw new Error(`moeDown: residual must be f32 [${t}, ${n}]`);
  }
  return pending(
    { elems: t * n, dtype: 'f32', dims: [t, n] },
    'moeDown',
    [gluLin, route, down.w, down.scales, down.bias, residual],
    undefined,
    [opts.bits, opts.groupSize],
  );
}

/** Checks one routed layer's weights against an input of k values per row
 *  and the route of t tokens. Returns C, the weight's columns. */
function checkExpertWeight(
  op: string,
  { w, scales, bias }: QuantExpertWeight,
  k: number,
  route: Value,
  t: number,
  opts: { bits: 8 | 4; groupSize: number },
): number {
  const { bits, groupSize } = opts;
  if (bits !== 8 && bits !== 4) throw new Error(`${op}: bits must be 8 or 4, got ${bits}`);
  const wd = w.shape.dims;
  if (w.shape.dtype !== 'quantW' || wd?.length !== 2 || wd[0]! % k !== 0) {
    throw new Error(`${op}: w must be a quantW [E·${k}, C] weight`);
  }
  const [r, cols] = [wd[0]!, wd[1]!];
  const experts = r / k;
  if (w.shape.elems !== (r * cols * bits) / 32) {
    throw new Error(`${op}: quantW weight elems ${w.shape.elems} != rows·cols·${bits}/32`);
  }
  // A weight row is whole words.
  const wordCols = 32 / bits;
  if (k % 4 !== 0 || cols % wordCols !== 0) {
    throw new Error(
      `${op}: K ${k} must be a multiple of 4 and the weight's ${cols} columns of ${wordCols}`,
    );
  }
  if (groupSize <= 0 || groupSize % 4 !== 0 || cols % groupSize !== 0) {
    throw new Error(
      `${op}: groupSize ${groupSize} must be a multiple of 4 that divides the weight's ${cols} columns`,
    );
  }
  if (scales.shape.dtype !== 'f32' || scales.shape.elems !== (experts * cols * k) / groupSize) {
    throw new Error(`${op}: scales must be f32 [${(experts * cols) / groupSize}, ${k}]`);
  }
  if (bias.shape.dtype !== 'f32' || bias.shape.elems !== experts * cols) {
    throw new Error(`${op}: bias must be f32 [${experts}, ${cols}]`);
  }
  if (
    route.shape.dtype !== 'f32' ||
    route.shape.dims?.[0] !== t ||
    route.shape.dims[1] !== 2 * MOE_SLOTS
  ) {
    throw new Error(`${op}: route must be topk's f32 [${t}, ${2 * MOE_SLOTS}] output`);
  }
  return cols;
}

/** Fused gemv and argmax for greedy decoding: w [V,N] · x [1,N] to the argmax
 *  row index, lowest on ties. The logits vector never materializes, so the
 *  readback is one float.
 *
 *  x must be one row; teacher-forced paths use matmul. The result is always
 *  f32, since f16 is only exact to 2048 and would decode the wrong token on a
 *  larger vocabulary.
 *
 *  `bias`, f32 [V], adds to each row's dot before the argmax: an entry of
 *  -Infinity or -1e30 keeps that row from winning.
 *
 *  A quantW w is [K,V], as a Linear of K inputs and V outputs loads it,
 *  with `quant` its f32 scales [K/groupSize, V], bits and group size. The
 *  result is then the column of the highest x·w. It takes no bias. */
export function argmaxDot(
  w: Value,
  x: Value,
  bias?: Value,
  quant?: { scales: Value; bits: 8 | 4; groupSize: number },
): Value {
  const [xr, xn, xDtype] = want2d('argmaxDot.x', x, FLOAT_DTYPES);
  if (xr !== 1) throw new Error(`argmaxDot: x must be a single row, got ${xr}`);
  if (w.shape.dtype === 'quantW') {
    if (!quant) throw new Error('argmaxDot: a quantW weight needs scales, bits and groupSize');
    if (bias) throw new Error('argmaxDot: a quantW weight takes no bias');
    const { scales, bits, groupSize } = quant;
    const [k, v] = wantQuantW('argmaxDot', w, scales, bits);
    if (k !== xn) throw new Error(`argmaxDot: x cols ${xn} != w rows ${k}`);
    if (groupSize <= 0 || groupSize % 4 !== 0 || k % groupSize !== 0) {
      throw new Error(
        `argmaxDot: groupSize ${groupSize} must be a multiple of 4 that divides K ${k}`,
      );
    }
    if (scales.shape.elems !== (k / groupSize) * v) {
      throw new Error(`argmaxDot: scales must be f32 [K/groupSize, V] = [${k / groupSize}, ${v}]`);
    }
    return pending(
      { elems: 1, dtype: 'f32', dims: [1, 1] },
      'argmaxDot',
      [w, x, scales],
      undefined,
      [bits, groupSize],
    );
  }
  if (quant) throw new Error('argmaxDot: scales, bits and groupSize apply to a quantW weight only');
  const [, n, wDtype] = want2d('argmaxDot.w', w, FLOAT_DTYPES);
  if (xn !== n) throw new Error(`argmaxDot: x cols ${xn} != w cols ${n}`);
  if (wDtype !== xDtype) {
    throw new Error(`argmaxDot: w dtype ${wDtype} must match x's ${xDtype}`);
  }
  const rows = w.shape.dims![0]!;
  if (bias && (bias.shape.dtype !== 'f32' || bias.shape.elems !== rows)) {
    throw new Error(
      `argmaxDot: bias must be f32 [${rows}], got ${bias.shape.dtype} [${bias.shape.elems}]`,
    );
  }
  return pending(
    { elems: 1, dtype: 'f32', dims: [1, 1] },
    'argmaxDot',
    bias ? [w, x, bias] : [w, x],
  );
}
