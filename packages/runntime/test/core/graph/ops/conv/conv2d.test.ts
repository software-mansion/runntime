import { describe, expect, it } from 'vitest';
import { ACT_CODE, conv2d } from '../../../../../src/core/graph/ops.ts';
import { pending, type Value } from '../../../../../src/core/graph/value.ts';
import { hwc4Input, input } from '../../values.ts';

/** A conv weight as nn.Conv2d packs it at load: [cOut, cIn/groups·kH·kW]
 *  tagged hwc4. */
function packedWeight(cOut: number, cols: number, dtype: 'f32' | 'f16' = 'f16'): Value {
  return pending({ elems: cOut * cols, dtype, dims: [cOut, cols], layout: 'hwc4' }, 'reshape', []);
}

const plain = { stride: 1, padding: 0, groups: 1 };

describe('conv2d', () => {
  // out = floor((in + 2·padding − k) / stride) + 1, per side
  it.each([
    {
      name: '3×3, stride 1, padding 1 keeps the size',
      h: 16,
      w: 16,
      k: 3,
      stride: 1,
      padding: 1,
      out: [16, 16],
    },
    {
      name: '3×3, stride 2, padding 1 halves it',
      h: 32,
      w: 32,
      k: 3,
      stride: 2,
      padding: 1,
      out: [16, 16],
    },
    {
      name: '3×3, stride 2, padding 1 on an odd size rounds up',
      h: 33,
      w: 33,
      k: 3,
      stride: 2,
      padding: 1,
      out: [17, 17],
    },
    {
      name: '3×3, no padding shrinks by 2',
      h: 10,
      w: 12,
      k: 3,
      stride: 1,
      padding: 0,
      out: [8, 10],
    },
    { name: '1×1 keeps the size', h: 7, w: 5, k: 1, stride: 1, padding: 0, out: [7, 5] },
    {
      name: 'a kernel as large as the input gives 1×1',
      h: 4,
      w: 4,
      k: 4,
      stride: 1,
      padding: 0,
      out: [1, 1],
    },
  ])('$name', ({ h, w, k, stride, padding, out }) => {
    const c = conv2d(hwc4Input(8, h, w), packedWeight(16, 8 * k * k), undefined, {
      kernelSize: k,
      stride,
      padding,
      groups: 1,
    });
    expect(c.shape).toEqual(hwc4Input(16, out[0]!, out[1]!).shape);
  });

  // out = floor((in + pad before + pad after − k) / stride) + 1, per axis.
  // TensorFlow's SAME gives ceil(in / stride): at stride 2 it pads k − 2 in
  // all on an even size, the smaller half first, and k − 1 on an odd one.
  it.each([
    {
      name: 'TF SAME, 3×3 at stride 2 on an even size: 0 before, 1 after',
      h: 224,
      w: 224,
      k: 3,
      pads: { padBottom: 1, padRight: 1 },
      out: [112, 112],
    },
    {
      name: 'TF SAME, 5×5 at stride 2 on an even size: 1 before, 2 after',
      h: 192,
      w: 192,
      k: 5,
      pads: { padTop: 1, padBottom: 2, padLeft: 1, padRight: 2 },
      out: [96, 96],
    },
    {
      name: 'TF SAME, 3×3 at stride 2 on an odd size: 1 before, 1 after',
      h: 7,
      w: 7,
      k: 3,
      pads: { padTop: 1, padBottom: 1, padLeft: 1, padRight: 1 },
      out: [4, 4],
    },
    {
      name: 'TF SAME, 5×5 at stride 2 on an odd size: 2 before, 2 after',
      h: 7,
      w: 7,
      k: 5,
      pads: { padTop: 2, padBottom: 2, padLeft: 2, padRight: 2 },
      out: [4, 4],
    },
    {
      name: 'rows padded and columns not',
      h: 10,
      w: 10,
      k: 3,
      pads: { padTop: 2, padBottom: 1 },
      out: [6, 4],
    },
    {
      name: 'one side only, which the other axis does not see',
      h: 9,
      w: 12,
      k: 5,
      pads: { padLeft: 3 },
      out: [3, 6],
    },
  ])('sizes the output for $name', ({ h, w, k, pads, out }) => {
    const c = conv2d(hwc4Input(8, h, w), packedWeight(16, 8 * k * k), undefined, {
      kernelSize: k,
      stride: 2,
      groups: 1,
      ...pads,
    });
    expect(c.shape).toEqual(hwc4Input(16, out[0]!, out[1]!).shape);
  });

  it('pads nothing when no padding is given', () => {
    const c = conv2d(hwc4Input(8, 10, 12), packedWeight(16, 72), undefined, {
      kernelSize: 3,
      stride: 1,
      groups: 1,
    });
    expect(c.shape.dims).toEqual([16, 8, 10]);
  });

  it('keeps the four pads in attrs, `padding` as all four', () => {
    const weight = packedWeight(16, 72);
    const uneven = conv2d(hwc4Input(8, 10, 10), weight, undefined, {
      kernelSize: 3,
      stride: 2,
      groups: 1,
      padTop: 1,
      padBottom: 2,
      padLeft: 3,
      padRight: 4,
    });
    // attrs: kH, kW, stride, padTop, groups, hasBias, act, winograd,
    // padBottom, padLeft, padRight, strideW
    expect(uneven.pending?.attrs).toEqual([3, 3, 2, 1, 1, 0, ACT_CODE.none, 0, 2, 3, 4, 2]);
    const even = conv2d(hwc4Input(8, 10, 10), weight, undefined, {
      ...plain,
      kernelSize: 3,
      padding: 1,
    });
    expect(even.pending?.attrs).toEqual([3, 3, 1, 1, 1, 0, ACT_CODE.none, 0, 1, 1, 1, 1]);
  });

  it.each(['padTop', 'padBottom', 'padLeft', 'padRight'] as const)(
    'rejects padding together with %s',
    (side) => {
      expect(() =>
        conv2d(hwc4Input(8, 6, 6), packedWeight(16, 72), undefined, {
          ...plain,
          kernelSize: 3,
          [side]: 0,
        }),
      ).toThrow(/padding excludes padTop\/padBottom\/padLeft\/padRight/);
    },
  );

  it.each([
    {
      name: 'a negative pad',
      pads: { padTop: -1 },
      error: /padTop -1 must be an integer of 0 or more/,
    },
    { name: 'a fractional pad', pads: { padRight: 0.5 }, error: /padRight 0.5 must be an integer/ },
    { name: 'a negative padding', pads: { padding: -2 }, error: /padding -2 must be an integer/ },
  ])('rejects $name', ({ pads, error }) => {
    expect(() =>
      conv2d(hwc4Input(8, 6, 6), packedWeight(16, 72), undefined, {
        kernelSize: 3,
        stride: 1,
        groups: 1,
        ...pads,
      }),
    ).toThrow(error);
  });

  it('takes a stride per axis, rows first', () => {
    const c = conv2d(hwc4Input(8, 10, 10), packedWeight(4, 72), undefined, {
      ...plain,
      kernelSize: 3,
      stride: [1, 2],
    });
    expect(c.shape.dims).toEqual([4, 8, 4]);
  });

  it('takes a non-square kernel', () => {
    const c = conv2d(hwc4Input(8, 10, 10), packedWeight(4, 8 * 1 * 3), undefined, {
      ...plain,
      kernelSize: [1, 3],
    });
    expect(c.shape.dims).toEqual([4, 10, 8]);
  });

  it('runs depthwise when groups equals the channel count', () => {
    const c = conv2d(hwc4Input(8, 6, 6), packedWeight(8, 9), undefined, {
      ...plain,
      kernelSize: 3,
      padding: 1,
      groups: 8,
    });
    expect(c.shape).toEqual(hwc4Input(8, 6, 6).shape);
  });

  it('takes a bias and a fused activation', () => {
    const x = hwc4Input(8, 6, 6);
    const weight = packedWeight(16, 8);
    const bias = input([16], 'f16');
    const c = conv2d(x, weight, bias, { ...plain, kernelSize: 1, activation: 'silu' });
    expect(c.pending?.inputs).toEqual([x, weight, bias]);
    // attrs: kH, kW, stride, padding, groups, hasBias, act, winograd
    expect(c.pending?.attrs?.[6]).toBe(ACT_CODE.silu);
    expect(c.pending?.attrs?.[7]).toBe(0);
  });

  it.each(['silu', 'gelu', 'relu', 'relu6', 'swooshL', 'swooshR'] as const)(
    'fuses %s',
    (activation) => {
      const c = conv2d(hwc4Input(8, 6, 6), packedWeight(16, 8), undefined, {
        ...plain,
        kernelSize: 1,
        activation,
      });
      expect(c.pending?.attrs?.[6]).toBe(ACT_CODE[activation]);
    },
  );

  it('takes winograd with a pad of 1 given for each side', () => {
    const c = conv2d(hwc4Input(8, 6, 6), packedWeight(16, 72), undefined, {
      kernelSize: 3,
      stride: 1,
      groups: 1,
      padTop: 1,
      padBottom: 1,
      padLeft: 1,
      padRight: 1,
      winograd: true,
    });
    expect(c.pending?.attrs?.[7]).toBe(1);
  });

  it('marks a winograd conv', () => {
    const c = conv2d(hwc4Input(8, 6, 6), packedWeight(16, 72), undefined, {
      ...plain,
      kernelSize: 3,
      padding: 1,
      winograd: true,
    });
    expect(c.shape).toEqual(hwc4Input(16, 6, 6).shape);
    expect(c.pending?.attrs?.[7]).toBe(1);
  });

  it.each([
    { name: 'a 1×1 kernel', kernelSize: 1, padding: 0 },
    { name: 'stride 2', stride: 2 },
    { name: 'no padding', padding: 0 },
    { name: 'depthwise groups', groups: 8, cols: 9, cOut: 8 },
    // Winograd's tiles assume one row and column of zeros on every side.
    {
      name: 'pads that differ',
      padding: undefined,
      pads: { padTop: 1, padBottom: 2, padLeft: 1, padRight: 1 },
    },
    { name: 'one pad left out', padding: undefined, pads: { padTop: 1, padBottom: 1, padLeft: 1 } },
  ])(
    'rejects winograd on $name',
    ({
      kernelSize = 3,
      stride = 1,
      padding = 1,
      pads,
      groups = 1,
      cols = 8 * kernelSize ** 2,
      cOut = 16,
    }) => {
      expect(() =>
        conv2d(hwc4Input(8, 6, 6), packedWeight(cOut, cols), undefined, {
          kernelSize,
          stride,
          ...(pads ?? { padding }),
          groups,
          winograd: true,
        }),
      ).toThrow(/winograd needs a 3×3, stride 1, padding 1, groups 1 conv/);
    },
  );

  it.each([
    { name: 'a row-major input', x: input([8, 6, 6], 'f16'), error: /input must be hwc4-stored/ },
    { name: 'a zero kernel', kernelSize: 0, error: /kernelSize must be positive integer/ },
    { name: 'a fractional kernel', kernelSize: 1.5, error: /kernelSize must be positive integer/ },
    {
      name: 'groups that are neither 1 nor depthwise',
      groups: 2,
      error: /groups=2 is neither 1 nor depthwise/,
    },
    {
      name: 'an unpacked weight',
      weight: input([16, 8], 'f16'),
      error: /weight must be the hwc4 mat4-tile packing/,
    },
    {
      name: 'weight cols that do not match the kernel',
      weight: packedWeight(16, 9),
      error: /weight cols 9 != C_in\/groups·kH·kW = 8·1·1/,
    },
    {
      name: 'an f32 weight on an f16 input',
      weight: packedWeight(16, 8, 'f32'),
      error:
        /the f16 input must have the weight's dtype, f32: call model\.half\(\) before loadStateDict, or store the input with toHwc4\(x, 'f32'\)/,
    },
    {
      name: 'an f16 weight on an f32 input',
      x: hwc4Input(8, 6, 6, 'f32'),
      error:
        /the f32 input must have the weight's dtype, f16: call model\.float\(\) before loadStateDict, or store the input with toHwc4\(x, 'f16'\)/,
    },
    {
      name: 'an f32 bias on an f16 weight',
      bias: input([16]),
      error: /bias must be f16, like the weight, with 16 elems/,
    },
    {
      name: 'an f16 bias on an f32 weight',
      x: hwc4Input(8, 6, 6, 'f32'),
      weight: packedWeight(16, 8, 'f32'),
      bias: input([16], 'f16'),
      error: /bias must be f32, like the weight, with 16 elems/,
    },
    {
      name: 'a bias of the wrong length',
      bias: input([8], 'f16'),
      error: /bias must be f16, like the weight, with 16 elems/,
    },
  ])('rejects $name', ({ x, weight, bias, kernelSize = 1, groups = 1, error }) => {
    expect(() =>
      conv2d(x ?? hwc4Input(8, 6, 6), weight ?? packedWeight(16, 8), bias, {
        ...plain,
        kernelSize,
        groups,
      }),
    ).toThrow(error);
  });

  it('gives an f32 map from an f32 weight, input and bias', () => {
    const c = conv2d(hwc4Input(8, 6, 6, 'f32'), packedWeight(16, 72, 'f32'), input([16]), {
      ...plain,
      kernelSize: 3,
      padding: 1,
    });
    expect(c.shape).toEqual(hwc4Input(16, 6, 6, 'f32').shape);
  });

  it('rejects winograd on an f32 weight', () => {
    expect(() =>
      conv2d(hwc4Input(8, 6, 6, 'f32'), packedWeight(16, 72, 'f32'), undefined, {
        ...plain,
        kernelSize: 3,
        padding: 1,
        winograd: true,
      }),
    ).toThrow(
      expect.objectContaining({
        name: 'Error',
        message: 'conv2d: winograd has no f32 kernel yet, run the model in f16 with half()',
      }),
    );
  });

  it('rejects depthwise groups when out channels differ from in channels', () => {
    expect(() =>
      conv2d(hwc4Input(8, 6, 6), packedWeight(16, 9), undefined, {
        ...plain,
        kernelSize: 3,
        groups: 8,
      }),
    ).toThrow(/neither 1 nor depthwise \(cIn=8, cOut=16\)/);
  });
});
