import { pending, Value } from '../../value.ts';
import {
  MATMUL_QUANT_TILED_BK,
  matmulQuantTiledEligible,
} from '../../../kernels/matmul/matmulQuantTiled.ts';
import { ACT_CODE, FLOAT_DTYPES, want2d, wantQuantW, type SlotAct } from '../shared.ts';

/** Strided, dilated 1-D convolution over time-major [T_in, C_in], with w
 *  tap-major [kernelSize·C_in, C_out]. Tap j reads frame j·dilation of the
 *  window, so the window spans dilation·(kernelSize − 1) + 1 frames.
 *
 *  `padding` takes torch's number, 'valid' or 'same'; padLeft and padRight pad
 *  each side independently instead, and span − 1 on the left is causal.
 *  Passing both is an error, and every pad must stay below the span — an
 *  output frame computed from padding alone is a model bug.
 *
 *  `bias` and `activation` fold into the epilogue as act(conv + bias).
 *
 *  A quantW w takes f32 `scales`, `bits` and `groupSize`, with the scales of
 *  the torch weight: one per groupSize values of a torch row. For a Conv1d,
 *  torch rows are [C_out, C_in·kernelSize] and the scales are stored
 *  [C_in·kernelSize / groupSize, C_out]. `transposedKernel` marks the weight
 *  of a ConvTranspose1d with that kernel, run as this conv: torch rows are
 *  [C_in, out·transposedKernel] with out = C_out·kernelSize /
 *  transposedKernel a multiple of 4, and the scales are stored as is.
 *
 *  `groups` is 1, or C_in for a depthwise conv, whose w is tap-major
 *  [kernelSize, C_in]. A depthwise conv runs causal only: stride 1, no
 *  dilation, padLeft kernelSize − 1, no bias, activation or quantW weight,
 *  and C_in a multiple of 4. Anything else throws. */
export function conv1d(
  x: Value,
  w: Value,
  opts: {
    kernelSize: number;
    stride: number;
    dilation?: number;
    padding?: number | 'valid' | 'same';
    padLeft?: number;
    padRight?: number;
    bias?: Value;
    activation?: SlotAct;
    scales?: Value;
    bits?: 8 | 4;
    groupSize?: number;
    transposedKernel?: number;
    groups?: number;
  },
): Value {
  const { kernelSize, stride, padding, bias, activation, scales, bits, groupSize } = opts;
  if (opts.groups !== undefined && opts.groups !== 1) return depthwiseConv1d(x, w, opts);
  const transposedKernel = opts.transposedKernel ?? 0;
  const dilation = opts.dilation ?? 1;
  if (padding !== undefined && (opts.padLeft !== undefined || opts.padRight !== undefined)) {
    throw new Error('conv1d: padding excludes padLeft/padRight — give one form or the other');
  }
  const [tIn, cIn, dtype] = want2d('conv1d', x, FLOAT_DTYPES);
  const quant = w.shape.dtype === 'quantW';
  let wRows: number;
  let cOut: number;
  if (quant) {
    if (!scales || !bits || !groupSize) {
      throw new Error('conv1d: quantW weights need scales, bits and groupSize');
    }
    [wRows, cOut] = wantQuantW('conv1d', w, scales, bits);
    if (cIn % 4 !== 0 || !matmulQuantTiledEligible(kernelSize * cIn, cOut)) {
      throw new Error(
        `conv1d: a quantW weight needs C_in and C_out multiples of 4 and kernelSize·C_in of ${MATMUL_QUANT_TILED_BK}, got kernelSize ${kernelSize}, C_in ${cIn}, C_out ${cOut}`,
      );
    }
    checkQuantScales(scales, groupSize, { cIn, cOut, kernelSize, transposedKernel });
  } else {
    if (scales || bits || groupSize || transposedKernel) {
      throw new Error(
        'conv1d: scales/bits/groupSize/transposedKernel apply to quantW weights only',
      );
    }
    let wDtype: string;
    [wRows, cOut, wDtype] = want2d('conv1d.w', w, FLOAT_DTYPES);
    if (wDtype !== dtype) {
      throw new Error(`conv1d: weight dtype ${wDtype} must match the input's ${dtype}`);
    }
  }
  if (!Number.isInteger(kernelSize) || kernelSize < 1 || !Number.isInteger(stride) || stride < 1) {
    throw new Error(
      `conv1d: kernelSize ${kernelSize} and stride ${stride} must be positive integers`,
    );
  }
  if (!Number.isInteger(dilation) || dilation < 1) {
    throw new Error(`conv1d: dilation ${dilation} must be a positive integer`);
  }
  const span = dilation * (kernelSize - 1) + 1;
  let padLeft: number;
  let padRight: number;
  if (padding === 'valid') {
    padLeft = 0;
    padRight = 0;
  } else if (padding === 'same') {
    if (stride !== 1) {
      throw new Error(`conv1d: padding 'same' requires stride 1, got ${stride}`);
    }
    padLeft = Math.floor((span - 1) / 2);
    padRight = span - 1 - padLeft;
  } else {
    padLeft = padding ?? opts.padLeft ?? 0;
    padRight = padding ?? opts.padRight ?? 0;
  }
  for (const [name, pad] of [
    ['padLeft', padLeft],
    ['padRight', padRight],
  ] as const) {
    if (!Number.isInteger(pad) || pad < 0 || pad >= span) {
      const given = typeof padding === 'number' ? `padding ${padding}` : `${name} ${pad}`;
      throw new Error(`conv1d: ${given} must be an integer in [0, ${span}), the window span`);
    }
  }
  if (wRows !== kernelSize * cIn) {
    throw new Error(`conv1d: w rows ${wRows} != kernelSize·C_in = ${kernelSize}·${cIn}`);
  }
  if (tIn + padLeft + padRight < span) {
    throw new Error(
      `conv1d: padded frames ${tIn}+${padLeft}+${padRight} < window span ${span} — no output`,
    );
  }
  if (bias && (bias.shape.dtype !== dtype || bias.shape.elems !== cOut)) {
    throw new Error(
      `conv1d: bias must be ${dtype} [C_out] = ${cOut} elems, got (${bias.shape.elems},${bias.shape.dtype})`,
    );
  }
  const act = activation ? ACT_CODE[activation] : 0;
  const tOut = Math.floor((tIn + padLeft + padRight - span) / stride) + 1;
  return pending(
    { elems: tOut * cOut, dtype, dims: [tOut, cOut] },
    'conv1d',
    [x, w, ...(scales ? [scales] : []), ...(bias ? [bias] : [])],
    undefined,
    [
      kernelSize,
      stride,
      padLeft,
      padRight,
      bias ? 1 : 0,
      act,
      dilation,
      bits ?? 0,
      groupSize ?? 0,
      transposedKernel,
    ],
  );
}

/** conv1d's depthwise case: each channel of x [T, C] mixes its own last
 *  kernelSize frames with w tap-major [kernelSize, C]. */
function depthwiseConv1d(x: Value, w: Value, opts: Parameters<typeof conv1d>[2]): Value {
  const [t, c, dtype] = want2d('conv1d', x, FLOAT_DTYPES);
  const { kernelSize, groups } = opts;
  const refuse = (what: string) => new Error(`conv1d: ${what}, got groups ${groups}`);
  if (groups !== c) throw refuse(`groups must be 1 or C_in = ${c}`);
  if (w.shape.dtype === 'quantW' || opts.scales) {
    throw refuse('a depthwise conv takes a float weight, not a quantW one');
  }
  const [wRows, wCols, wDtype] = want2d('conv1d.w', w, FLOAT_DTYPES);
  if (wRows !== kernelSize || wCols !== c) {
    throw refuse(
      `a depthwise weight must be [kernelSize, C_in] = [${kernelSize}, ${c}], not [${wRows}, ${wCols}]`,
    );
  }
  if (wDtype !== dtype) {
    throw new Error(`conv1d: weight dtype ${wDtype} must match the input's ${dtype}`);
  }
  const causal =
    opts.stride === 1 &&
    (opts.dilation ?? 1) === 1 &&
    opts.padding === undefined &&
    opts.padLeft === kernelSize - 1 &&
    (opts.padRight ?? 0) === 0;
  if (!causal || opts.bias || opts.activation) {
    throw refuse(
      `a depthwise conv runs causal only: stride 1, no dilation, padLeft kernelSize − 1 = ${kernelSize - 1}, no padRight, bias or activation`,
    );
  }
  if (c % 4 !== 0) throw refuse(`a depthwise conv needs C_in a multiple of 4, not ${c}`);
  return pending({ elems: t * c, dtype, dims: [t, c] }, 'depthwiseConv1d', [x, w], undefined, [
    kernelSize,
  ]);
}

/** Throws unless `scales` hold one scale per groupSize values of each torch
 *  row of a quantW conv1d weight, as conv1d describes. */
function checkQuantScales(
  scales: Value,
  groupSize: number,
  geom: { cIn: number; cOut: number; kernelSize: number; transposedKernel: number },
): void {
  const { cIn, cOut, kernelSize, transposedKernel } = geom;
  let rows = cOut;
  let cols = cIn * kernelSize;
  if (transposedKernel > 0) {
    const stride = transposedKernel / kernelSize;
    if (!Number.isInteger(stride) || cOut % (4 * stride) !== 0) {
      throw new Error(
        `conv1d: transposedKernel ${transposedKernel} must be kernelSize ${kernelSize} times a stride s with C_out ${cOut} a multiple of 4·s`,
      );
    }
    rows = cIn;
    cols = (cOut / stride) * transposedKernel;
  }
  if (!Number.isInteger(groupSize) || groupSize < 1 || cols % groupSize !== 0) {
    throw new Error(`conv1d: groupSize ${groupSize} must divide the torch row of ${cols} values`);
  }
  const elems = (rows * cols) / groupSize;
  if (scales.shape.elems !== elems) {
    throw new Error(
      `conv1d: scales must be f32 with ${elems} elems, one per ${groupSize} values of ${rows} torch rows, got ${scales.shape.elems}`,
    );
  }
}

/** GLU then a causal depthwise conv over time, in one dispatch. x [T, 2C] is
 *  clamped to [lo, hi] and gated, first half by σ of the second; w tap-major
 *  [kernelSize, C] then mixes each channel's last kernelSize frames.
 *  Returns [T, C]. C must be a multiple of 4. */
export function gluConv1d(x: Value, w: Value, opts: { lo: number; hi: number }): Value {
  const [t, cols, dtype] = want2d('gluConv1d', x, FLOAT_DTYPES);
  const [kernelSize, c, wDtype] = want2d('gluConv1d.w', w, FLOAT_DTYPES);
  if (wDtype !== dtype) {
    throw new Error(`gluConv1d: weight dtype ${wDtype} must match the input's ${dtype}`);
  }
  if (cols !== 2 * c || c % 4 !== 0) {
    throw new Error(`gluConv1d: x cols ${cols} must be 2·C for weight [K, C], C a multiple of 4`);
  }
  const { lo, hi } = opts;
  if (!(lo <= hi)) throw new Error(`gluConv1d: lo (${lo}) must be <= hi (${hi})`);
  return pending({ elems: t * c, dtype, dims: [t, c] }, 'gluConv1d', [x, w], undefined, [
    kernelSize,
    lo,
    hi,
  ]);
}

/** The convolution module of a causal-trained Zipformer in one dispatch: a GLU
 *  (first half of x gated by σ of the second), a causal and a centred
 *  depthwise conv over the gated frames, their sum, SwooshR. x is [T, 2C],
 *  the result [T, C], with C a multiple of 4.
 *
 *  The centred conv has an odd number of taps K, `weight` being tap-major
 *  [K, C]; the causal one reads the last K/2 + 1 frames, `causal` being
 *  [⌊K/2⌋ + 1, C]. Frames outside x count as 0. `edgeScale` [2K, C] is added
 *  to the centred conv's scale of 1, its first K rows at the first K frames
 *  and its last K at the last K. Every weight has the dtype of x. */
export function gluChunkwiseConv1d(
  x: Value,
  opts: { causal: Value; causalBias: Value; weight: Value; bias: Value; edgeScale: Value },
): Value {
  const [t, cols, dtype] = want2d('gluChunkwiseConv1d', x, FLOAT_DTYPES);
  const [kernelSize, c] = want2d('gluChunkwiseConv1d.weight', opts.weight, FLOAT_DTYPES);
  if (cols !== 2 * c || c % 4 !== 0) {
    throw new Error(
      `gluChunkwiseConv1d: x cols ${cols} must be 2·C for weight [K, C] = [${kernelSize}, ${c}], C a multiple of 4`,
    );
  }
  if (kernelSize % 2 !== 1) {
    throw new Error(`gluChunkwiseConv1d: the centred conv needs odd taps, got ${kernelSize}`);
  }
  const elems = {
    causal: ((kernelSize + 1) / 2) * c,
    causalBias: c,
    weight: kernelSize * c,
    bias: c,
    edgeScale: 2 * kernelSize * c,
  };
  for (const name of ['causal', 'causalBias', 'weight', 'bias', 'edgeScale'] as const) {
    const { shape } = opts[name];
    if (shape.dtype !== dtype || shape.elems !== elems[name]) {
      throw new Error(
        `gluChunkwiseConv1d: ${name} must be ${dtype} with ${elems[name]} elems, got (${shape.elems},${shape.dtype})`,
      );
    }
  }
  const { causal, causalBias, weight, bias, edgeScale } = opts;
  return pending(
    { elems: t * c, dtype, dims: [t, c] },
    'gluChunkwiseConv1d',
    [x, causal, causalBias, weight, bias, edgeScale],
    undefined,
    [kernelSize],
  );
}
