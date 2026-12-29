/** Reductions and normalizations over the last dim. */

import { hwc4Meta, pending, Value, type ValueMeta } from '../value.ts';
import { FLOAT_DTYPES, hwc4Dtype, isHwc4, WINDOW_INF, want2d, wantHwc4 } from './shared.ts';

/** Mean over the last axis: [M,N] to [M,1]. */
export function mean(x: Value): Value {
  const [m, , dtype] = want2d('mean', x, FLOAT_DTYPES);
  return pending({ elems: m, dtype, dims: [m, 1] }, 'mean', [x]);
}

/** Row-wise softmax over the last dim.
 *
 *  With `segments` ([M, 2] f32, a [start, end) range per row) x is M×M
 *  attention scores: row r keeps the keys in its range and window, r
 *  included, and the rest come out 0. Windows default to Infinity. */
export function softmax(
  x: Value,
  opts: { segments?: Value; windowLeft?: number; windowRight?: number } = {},
): Value {
  const [m, n, dtype] = want2d('softmax', x, FLOAT_DTYPES);
  const shape = { elems: m * n, dtype, dims: [m, n] };
  const { segments } = opts;
  if (!segments) return pending(shape, 'softmax', [x], undefined, [0, 0, 0]);
  if (m !== n) throw new Error(`softmax: a masked softmax needs square scores, got [${m}, ${n}]`);
  if (segments.shape.dtype !== 'f32' || segments.shape.elems !== 2 * m) {
    throw new Error(`softmax: segments must be f32 [${m}, 2]`);
  }
  const lower = (name: string, w = Infinity): number => {
    if (w === Infinity) return WINDOW_INF;
    if (!Number.isInteger(w) || w < 0) {
      throw new Error(`softmax: ${name} must be a non-negative integer or Infinity, got ${w}`);
    }
    return Math.min(w, WINDOW_INF);
  };
  const wl = lower('windowLeft', opts.windowLeft);
  const wr = lower('windowRight', opts.windowRight);
  return pending(shape, 'softmax', [x, segments], undefined, [1, wl, wr]);
}

/** Fused LayerNorm over the last dim, with torch's biased 1/N variance. eps
 *  rides the uniform, so it never keys a pipeline.
 *
 *  An hwc4 image [C, H, W] normalizes each pixel over its channels and stays
 *  hwc4, like torch's LayerNorm on the image permuted to [H, W, C]. Throws
 *  unless its C is a multiple of 4: a padding lane would take the bias. */
export function layerNorm(x: Value, weight: Value, eps = 1e-5, bias?: Value): Value {
  let n: number;
  let out: ValueMeta;
  if (isHwc4(x)) {
    const [c, h, w] = wantHwc4('layerNorm', x);
    if (c % 4 !== 0) {
      throw new Error(`layerNorm: an hwc4 image needs channels a multiple of 4, got ${c}`);
    }
    n = c;
    out = hwc4Meta(c, h, w, hwc4Dtype(x));
  } else {
    const [m, cols, dtype] = want2d('layerNorm', x, FLOAT_DTYPES);
    n = cols;
    out = { elems: m * n, dtype, dims: [m, n] };
  }
  const { dtype } = out;
  if (weight.shape.dtype !== dtype || weight.shape.elems !== n) {
    throw new Error(
      `layerNorm: weight must be ${dtype} [N] = ${n} elems, got (${weight.shape.elems},${weight.shape.dtype})`,
    );
  }
  if (bias !== undefined && (bias.shape.dtype !== dtype || bias.shape.elems !== n)) {
    throw new Error(
      `layerNorm: bias must be ${dtype} [N] = ${n} elems, got (${bias.shape.elems},${bias.shape.dtype})`,
    );
  }
  if (!(eps > 0)) throw new Error(`layerNorm: eps must be positive, got ${eps}`);
  const inputs = bias !== undefined ? [x, weight, bias] : [x, weight];
  return pending(out, 'layerNorm', inputs, eps);
}

/** RMSNorm over the last dim in one dispatch: x · rsqrt(mean(x²) + eps) ·
 *  weight. Sums in f32 even for f16 x, so x² never overflows.
 *
 *  `group` normalizes each run of `group` columns on its own (per-head
 *  norms); the weight is then `group` long, shared by every run, or N long
 *  with a slice per run. `residual` and `scale` turn the output into
 *  (residual + norm(x) · normScale) · scale; `normScale` defaults to 1.
 *
 *  `qkv` norms the heads of a fused q | k | v row with their own weights,
 *  `group` being the head size: `weight` scales the first `qHeads` runs of
 *  each row, `kWeight` the next `kvHeads`, and the runs after them (v) are
 *  normed with no weight. Both weights are then `group` long. */
export function rmsNorm(
  x: Value,
  weight: Value,
  eps = 1e-6,
  opts: {
    group?: number;
    residual?: Value;
    scale?: number;
    normScale?: number;
    qkv?: { kWeight: Value; qHeads: number; kvHeads: number };
  } = {},
): Value {
  const [m, n, dtype] = want2d('rmsNorm', x, FLOAT_DTYPES);
  const { group = n, residual, scale = 1, normScale = 1, qkv } = opts;
  if (!Number.isInteger(group) || group < 1 || n % group !== 0) {
    throw new Error(`rmsNorm: group ${group} must divide the row width ${n}`);
  }
  const wl = weight.shape.elems;
  if (weight.shape.dtype !== dtype || (wl !== group && wl !== n)) {
    const lens = group === n ? `${n}` : `${group} or ${n}`;
    throw new Error(
      `rmsNorm: weight must be ${dtype} with ${lens} elems, got (${wl},${weight.shape.dtype})`,
    );
  }
  if (!(eps > 0)) throw new Error(`rmsNorm: eps must be positive, got ${eps}`);
  if (residual && (residual.shape.dtype !== dtype || residual.shape.elems !== m * n)) {
    throw new Error(`rmsNorm: residual must be ${dtype} [${m}, ${n}]`);
  }
  const { kWeight, qHeads = 0, kvHeads = 0 } = qkv ?? {};
  if (kWeight) {
    const isCount = (v: number) => Number.isInteger(v) && v >= 1;
    if (!isCount(qHeads) || !isCount(kvHeads) || qHeads + kvHeads > n / group) {
      throw new Error(
        `rmsNorm: qkv needs qHeads ${qHeads} and kvHeads ${kvHeads} positive, with at most ${n / group} heads in a row`,
      );
    }
    for (const [name, w] of [['weight', weight] as const, ['kWeight', kWeight] as const]) {
      if (w.shape.dtype !== dtype || w.shape.elems !== group) {
        throw new Error(
          `rmsNorm: qkv needs a ${dtype} ${name} of ${group} elems, got (${w.shape.elems},${w.shape.dtype})`,
        );
      }
    }
  }
  const inputs = [x, weight, ...(residual ? [residual] : []), ...(kWeight ? [kWeight] : [])];
  return pending({ elems: m * n, dtype, dims: [m, n] }, 'rmsNorm', inputs, eps, [
    group,
    scale,
    normScale,
    qHeads,
    kvHeads,
  ]);
}

/** Zipformer's BiasNorm over the last dim: x · exp(logScale) / √(mean((x −
 *  bias)²)). `bias` has a value per column, `logScale` one value, and the
 *  columns are a multiple of 4.
 *
 *  `bypass` returns original + (norm(x) − original) · scale instead, `scale`
 *  having a value per column, in the same dispatch. */
export function biasNorm(
  x: Value,
  bias: Value,
  logScale: Value,
  opts: { bypass?: { original: Value; scale: Value } } = {},
): Value {
  const [m, n, dtype] = want2d('biasNorm', x, FLOAT_DTYPES);
  if (n % 4 !== 0) throw new Error(`biasNorm: cols ${n} must be a multiple of 4`);
  const { bypass } = opts;
  const inputs = [x, bias, logScale, ...(bypass ? [bypass.original, bypass.scale] : [])];
  const elems = [m * n, n, 1, m * n, n];
  for (const [i, name] of ['x', 'bias', 'logScale', 'original', 'bypass scale'].entries()) {
    const shape = inputs[i]?.shape;
    if (shape && (shape.dtype !== dtype || shape.elems !== elems[i])) {
      throw new Error(
        `biasNorm: ${name} must be ${dtype} with ${elems[i]} elems, got (${shape.elems},${shape.dtype})`,
      );
    }
  }
  return pending({ elems: m * n, dtype, dims: [m, n] }, 'biasNorm', inputs);
}

/** A weighted sum over each run of R rows: x [M, N] and `weights` of R values
 *  give [⌈M / R⌉, N]. A last run that x does not fill repeats the last row. */
export function poolRows(x: Value, weights: Value): Value {
  const [m, n, dtype] = want2d('poolRows', x, FLOAT_DTYPES);
  if (weights.shape.dtype !== dtype) {
    throw new Error(
      `poolRows: weights dtype ${weights.shape.dtype} must match the input's ${dtype}`,
    );
  }
  const rows = Math.ceil(m / weights.shape.elems);
  return pending({ elems: rows * n, dtype, dims: [rows, n] }, 'poolRows', [x, weights]);
}

/** Router top-k plus softmax over the selected logits, lowest index on ties.
 *  Packed [M, 2k]: ids first, then weights, descending by logit. k=4 only. */
export function topk(x: Value, k: number): Value {
  const [m, n] = want2d('topk', x, FLOAT_DTYPES);
  if (k !== 4) throw new Error(`topk: only k=4 is supported, got ${k}`);
  if (n < k) throw new Error(`topk: need at least ${k} columns, got ${n}`);
  return pending({ elems: m * 2 * k, dtype: 'f32', dims: [m, 2 * k] }, 'topk', [x]);
}

/** Sampler statistics of logit rows x [rows, cols], cut into `blocks` blocks
 *  of `block` columns from column 0; later columns are ignored. Out is f32
 *  [blocks·rows, 2], block-major: row b·rows + r holds, for block b of row r,
 *  the argmax over the block's first argmaxCols columns and the
 *  log-probability of that column over the whole block.
 *
 *  With `guide` (same shape and dtype as x) the argmax is over
 *  (1 + guideWeight)·x − guideWeight·guide; the log-probability stays x's.
 *
 *  With `held` (f32 column indices below `block`, blocks·rows of them) out is
 *  [blocks·rows, 3]: its third column is the log-probability of column
 *  held[b·rows + r] of block b of row r. */
export function logitStats(
  x: Value,
  opts: {
    blocks: number;
    block: number;
    argmaxCols: number;
    guide?: Value;
    guideWeight?: number;
    held?: Value;
  },
): Value {
  const [rows, cols, dtype] = want2d('logitStats', x, FLOAT_DTYPES);
  const { blocks, block, argmaxCols, guide, guideWeight = 0, held } = opts;
  const ints = [blocks, block, argmaxCols];
  if (!ints.every((v) => Number.isInteger(v) && v > 0) || argmaxCols > block) {
    throw new Error(
      `logitStats: blocks, block and argmaxCols ${ints} must be positive, argmaxCols <= block`,
    );
  }
  if (blocks * block > cols) {
    throw new Error(`logitStats: ${blocks} blocks of ${block} exceed ${cols} cols`);
  }
  if (guide && (guide.shape.dtype !== dtype || guide.shape.elems !== rows * cols)) {
    throw new Error(`logitStats: guide must be ${dtype} [${rows}, ${cols}] like x`);
  }
  if (!Number.isFinite(guideWeight)) throw new Error('logitStats: guideWeight must be finite');
  if (held && (held.shape.dtype !== 'f32' || held.shape.elems !== blocks * rows)) {
    throw new Error(`logitStats: held must be f32 with ${blocks * rows} elements`);
  }
  const width = held ? 3 : 2;
  return pending(
    { elems: blocks * rows * width, dtype: 'f32', dims: [blocks * rows, width] },
    'logitStats',
    [x, ...(guide ? [guide] : []), ...(held ? [held] : [])],
    undefined,
    [blocks, block, argmaxCols, guide ? 1 : 0, guideWeight, held ? 1 : 0],
  );
}
