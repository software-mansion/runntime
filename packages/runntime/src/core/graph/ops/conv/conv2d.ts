import { hwc4Meta, pending, Value } from '../../value.ts';
import { ACT_CODE, type ActName, wantHwc4 } from '../shared.ts';

/** The activations conv2d can fuse into its epilogue. */
export type ConvAct = Extract<ActName, 'silu' | 'gelu' | 'relu' | 'relu6' | 'swooshL' | 'swooshR'>;

/** The rows and columns of zeros a conv2d puts on each side of its input:
 *  `padding` on all four, or padTop, padBottom, padLeft and padRight, each 0
 *  when left out. `who` starts the message of the error it throws: for
 *  `padding` given together with a side's pad, and for a pad that is not an
 *  integer of 0 or more. */
export function conv2dPads(
  who: string,
  opts: {
    padding?: number;
    padTop?: number;
    padBottom?: number;
    padLeft?: number;
    padRight?: number;
  },
): { padTop: number; padBottom: number; padLeft: number; padRight: number } {
  const { padding, padTop, padBottom, padLeft, padRight } = opts;
  const perSide = { padTop, padBottom, padLeft, padRight };
  if (padding !== undefined && Object.values(perSide).some((pad) => pad !== undefined)) {
    throw new Error(
      `${who}: padding excludes padTop/padBottom/padLeft/padRight — give one form or the other`,
    );
  }
  const pads = {
    padTop: padding ?? padTop ?? 0,
    padBottom: padding ?? padBottom ?? 0,
    padLeft: padding ?? padLeft ?? 0,
    padRight: padding ?? padRight ?? 0,
  };
  for (const [name, pad] of Object.entries(pads)) {
    if (!Number.isInteger(pad) || pad < 0) {
      const given = padding !== undefined ? `padding ${padding}` : `${name} ${pad}`;
      throw new Error(`${who}: ${given} must be an integer of 0 or more`);
    }
  }
  return pads;
}

/** 2D convolution over hwc4-stored activations, with a torch-shaped surface.
 *  Input and output both stay hwc4, in the weight's dtype, f32 or f16, which
 *  the input and the bias must share. Groups are 1 or fully depthwise.
 *  `stride` is one number, or [rows, columns] as torch takes them.
 *  `padding` takes torch's number, 0 when left out; padTop, padBottom,
 *  padLeft and padRight pad each side independently instead, as TensorFlow's
 *  SAME does at stride 2, and passing both forms throws.
 *  `activation` fuses one of ConvAct into the kernel. `winograd` runs a
 *  3×3, stride 1, padding 1 conv as Winograd F(4×4, 3×3), with the weight
 *  packed by packConvWinogradF16; it is f16 only, and throws for an
 *  f32 weight. */
export function conv2d(
  x: Value,
  weight: Value,
  bias: Value | undefined,
  opts: {
    kernelSize: number | [number, number];
    stride: number | [number, number];
    padding?: number;
    padTop?: number;
    padBottom?: number;
    padLeft?: number;
    padRight?: number;
    groups: number;
    activation?: ConvAct;
    winograd?: boolean;
  },
): Value {
  const [cIn, h, w] = wantHwc4('conv2d', x);
  const { kernelSize, stride, groups } = opts;
  const [strideH, strideW] = typeof stride === 'number' ? [stride, stride] : stride;
  const { padTop, padBottom, padLeft, padRight } = conv2dPads('conv2d', opts);
  const [kH, kW] = typeof kernelSize === 'number' ? [kernelSize, kernelSize] : kernelSize;
  if (!Number.isInteger(kH) || kH < 1 || !Number.isInteger(kW) || kW < 1) {
    throw new Error(`conv2d: kernelSize must be positive integer(s), got ${kH}×${kW}`);
  }
  const dw = groups === cIn;
  if (groups !== 1 && !(dw && weight.shape.dims![0] === cIn)) {
    throw new Error(
      `conv2d: groups=${groups} is neither 1 nor depthwise (cIn=${cIn}, cOut=${weight.shape.dims![0]})`,
    );
  }
  const wd = weight.shape.dims;
  const dtype = weight.shape.dtype;
  if (
    (dtype !== 'f32' && dtype !== 'f16') ||
    !wd ||
    wd.length !== 2 ||
    weight.shape.layout !== 'hwc4'
  ) {
    throw new Error(
      'conv2d: weight must be the hwc4 mat4-tile packing (nn.Conv2d repacks at load) — an unpacked weight would be read as tiles',
    );
  }
  if (x.shape.dtype !== dtype) {
    const retype = dtype === 'f32' ? 'half()' : 'float()';
    throw new Error(
      `conv2d: the ${x.shape.dtype} input must have the weight's dtype, ${dtype}: call model.${retype} before loadStateDict, or store the input with toHwc4(x, '${dtype}')`,
    );
  }
  const [cOut, cin_kk] = wd as [number, number];
  if (cin_kk !== (cIn / groups) * kH * kW) {
    throw new Error(
      `conv2d: weight cols ${cin_kk} != C_in/groups·kH·kW = ${cIn / groups}·${kH}·${kW}`,
    );
  }
  if (bias !== undefined && (bias.shape.dtype !== dtype || bias.shape.elems !== cOut)) {
    throw new Error(`conv2d: bias must be ${dtype}, like the weight, with ${cOut} elems`);
  }
  const padOne = [padTop, padBottom, padLeft, padRight].every((pad) => pad === 1);
  if (
    opts.winograd &&
    (kH !== 3 || kW !== 3 || strideH !== 1 || strideW !== 1 || !padOne || groups !== 1)
  ) {
    const padding = padOne
      ? 'padding 1'
      : `pads ${padTop}, ${padBottom}, ${padLeft}, ${padRight} (top, bottom, left, right)`;
    throw new Error(
      `conv2d: winograd needs a 3×3, stride 1, padding 1, groups 1 conv, got ${kH}×${kW} stride ${strideH}×${strideW} ${padding} groups ${groups}`,
    );
  }
  if (opts.winograd && dtype === 'f32') {
    throw new Error('conv2d: winograd has no f32 kernel yet, run the model in f16 with half()');
  }
  const hOut = Math.floor((h + padTop + padBottom - kH) / strideH) + 1;
  const wOut = Math.floor((w + padLeft + padRight - kW) / strideW) + 1;
  const inputs: Value[] = bias !== undefined ? [x, weight, bias] : [x, weight];
  return pending(hwc4Meta(cOut, hOut, wOut, dtype), 'conv2dHwc4', inputs, undefined, [
    kH,
    kW,
    strideH,
    padTop,
    groups,
    bias !== undefined ? 1 : 0,
    ACT_CODE[opts.activation ?? 'none'],
    opts.winograd ? 1 : 0,
    padBottom,
    padLeft,
    padRight,
    strideW,
  ]);
}
