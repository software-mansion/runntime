/** Every conv2d kind gpu/dispatch/conv.ts can pick (1×1, split-K 1×1, tiled,
 *  generic, depthwise) in f16 and f32, the fused epilogues, conv1d,
 *  convTranspose2d and the other hwc4 image kernels. Shapes are YOLO26n at
 *  640, MobileNetV4-S at 224, DepthART, Moonshine, EmbeddingGemma 2's audio
 *  tower and MediaPipe Hands. */
import { abSuite, type AbCase, type Version } from '../ab.ts';
import type { ConvAct, Value } from '../../src/core/internal.ts';
import { chw, convWeight, packedConvWeight, quantWeight, randHwc4, randMat } from './inputs.ts';

interface Conv {
  cIn: number;
  cOut: number;
  /** The side of a square map, or its [height, width]. */
  hw: number | [number, number];
  k: number;
  stride?: number;
  depthwise?: boolean;
  act?: ConvAct;
  /** Adds a residual of the output's shape, which fuses into the conv. */
  residual?: boolean;
  /** What the map, the weight and the bias store. Default f16. A base whose
   *  conv2d reads f16 only throws on f32, which skips the case. */
  dtype?: 'f32' | 'f16';
}

function conv2d(name: string, o: Conv): AbCase {
  const { cIn, cOut, k, stride = 1, dtype = 'f16' } = o;
  const [h, wide] = typeof o.hw === 'number' ? [o.hw, o.hw] : o.hw;
  const groups = o.depthwise ? cIn : 1;
  const padding = (k - 1) >> 1;
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    build: (version) => {
      const x = randHwc4(version, cIn, h, wide, dtype);
      const w = convWeight(version, cOut, cIn, k, groups, dtype);
      const bias = version.upload(version.rand(cOut), { elems: cOut, dtype, dims: [cOut] });
      const hOut = Math.floor((h + 2 * padding - k) / stride) + 1;
      const wOut = Math.floor((wide + 2 * padding - k) / stride) + 1;
      const res = o.residual ? randHwc4(version, cOut, hOut, wOut, dtype) : undefined;
      // Built once here, so a base that refuses the dtype skips the case.
      version.lib.conv2d(x, w, bias, { kernelSize: k, stride, padding, groups });
      return () => {
        const y = version.lib.conv2d(x, w, bias, {
          kernelSize: k,
          stride,
          padding,
          groups,
          activation: o.act,
        });
        return res ? version.lib.add(res, y) : y;
      };
    },
  };
}

/** A stride 2 conv padded as TensorFlow's SAME pads an even map: (k − 1) / 2
 *  zeros after it and one fewer before. A base whose conv2d pads every side
 *  alike runs it the way a model had to there: the kernel grown to k + 1 by a
 *  row and a column of zeros in front, under symmetric padding, which reads
 *  the same taps. */
function sameConv2d(
  name: string,
  o: { cIn: number; cOut: number; hw: number; k: number; depthwise?: boolean },
): AbCase {
  const { cIn, cOut, hw, k } = o;
  const groups = o.depthwise ? cIn : 1;
  const kernels = cOut * (cIn / groups);
  const after = (k - 1) >> 1;
  return {
    name,
    needs: ['shader-f16'],
    build: (version) => {
      const { lib } = version;
      const x = randHwc4(version, cIn, hw, hw);
      const values = version.rand(kernels * k * k);
      const bias = version.upload(version.rand(cOut), { elems: cOut, dtype: 'f16', dims: [cOut] });
      const stored = packedConvWeight(version, values, cOut, cIn, k, groups);
      const perSide = () =>
        lib.conv2d(x, stored, bias, {
          kernelSize: k,
          stride: 2,
          padTop: after - 1,
          padBottom: after,
          padLeft: after - 1,
          padRight: after,
          groups,
        });
      if (perSide().shape.elems === lib.hwc4Meta(cOut, hw / 2, hw / 2, 'f16').elems) return perSide;

      const grown = new Float32Array(kernels * (k + 1) * (k + 1));
      for (let kernel = 0; kernel < kernels; kernel++) {
        for (let row = 0; row < k; row++) {
          for (let column = 0; column < k; column++) {
            grown[(kernel * (k + 1) + row + 1) * (k + 1) + column + 1] =
              values[(kernel * k + row) * k + column]!;
          }
        }
      }
      const weight = packedConvWeight(version, grown, cOut, cIn, k + 1, groups);
      return () =>
        lib.conv2d(x, weight, bias, { kernelSize: k + 1, stride: 2, padding: after, groups });
    },
  };
}

function image(
  name: string,
  c: number,
  hw: number,
  op: (version: Version, x: Value) => Value,
): AbCase {
  return {
    name,
    needs: ['shader-f16'],
    build: (version) => {
      const x = randHwc4(version, c, hw, hw);
      return () => op(version, x);
    },
  };
}

/** A random f32 hwc4 image. Throws on a base whose hwc4 is f16 only. */
function f32Hwc4(version: Version, c: number, h: number, w: number): Value {
  const x = randHwc4(version, c, h, w, 'f32');
  if (x.shape.dtype !== 'f32') throw new Error('hwc4 stores f16 only');
  return x;
}

function conv1d(
  name: string,
  tIn: number,
  cIn: number,
  cOut: number,
  k: number,
  stride: number,
  act?: 'tanh' | 'gelu',
  geometry: { padLeft?: number; padRight?: number; dilation?: number } = {},
): AbCase {
  return {
    name,
    build: (version) => {
      const x = randMat(version, tIn, cIn);
      // Random taps need no tap-major reorder: a permutation of them is as
      // random, and A and B draw the same numbers either way.
      const w = version.upload(version.rand(cOut * cIn * k), {
        elems: k * cIn * cOut,
        dtype: 'f32',
        dims: [k * cIn, cOut],
      });
      const call = () =>
        version.lib.conv1d(x, w, { kernelSize: k, stride, activation: act, ...geometry });
      // Built once here, so a base that refuses the geometry skips the case.
      call();
      return call;
    },
  };
}

/** conv1d with a quantW weight [k·cIn, cOut] and f32 scales [k·cIn /
 *  groupSize, cOut], one per groupSize values of a torch row [cOut, cIn·k]. */
function conv1dQuant(
  name: string,
  tIn: number,
  cIn: number,
  cOut: number,
  k: number,
  bits: 8 | 4,
  groupSize: number,
  geometry: { padLeft?: number; padRight?: number; dilation?: number } = {},
  dtype: 'f32' | 'f16' = 'f32',
): AbCase {
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    build: (version) => {
      const x = randMat(version, tIn, cIn, dtype);
      // The scales' values do not matter for timing.
      const { w, scales } = quantWeight(version, 1, k * cIn, cOut, bits, groupSize);
      const call = () =>
        version.lib.conv1d(x, w, {
          kernelSize: k,
          stride: 1,
          ...geometry,
          scales,
          bits,
          groupSize,
        });
      // Built once here, so a base without quantW conv1d skips the case.
      call();
      return call;
    },
  };
}

/** A quantized ConvTranspose1d cIn→out with kernel 2·stride, as the layer
 *  runs it: conv1d over 2 taps to stride·out channels, its scales [cIn,
 *  out·kernel / groupSize] in torch layout. */
function convTransposeQuant(
  name: string,
  tIn: number,
  cIn: number,
  out: number,
  stride: number,
  bits: 8 | 4,
  groupSize: number,
  dtype: 'f32' | 'f16' = 'f32',
): AbCase {
  const kernel = 2 * stride;
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    build: (version) => {
      const x = randMat(version, tIn, cIn, dtype);
      // As many scales as torch [cIn, out·kernel] has; their values do not
      // matter for timing.
      const { w, scales } = quantWeight(version, 1, 2 * cIn, stride * out, bits, groupSize);
      const call = () =>
        version.lib.conv1d(x, w, {
          kernelSize: 2,
          stride: 1,
          padLeft: 1,
          padRight: 1,
          scales,
          bits,
          groupSize,
          transposedKernel: kernel,
        });
      // Built once here, so a base without it skips the case.
      call();
      return call;
    },
  };
}

/** GLU then a causal depthwise conv over time: x [T, 2C], taps [K, C]. */
function gluConv1d(name: string, t: number, c: number, k: number, dtype: 'f32' | 'f16'): AbCase {
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    build: (version) => {
      // A base without the op throws here, which skips the case.
      const { gluConv1d: op } = version.lib;
      if (typeof op !== 'function') throw new Error('no gluConv1d op');
      const x = randMat(version, t, 2 * c, dtype);
      const w = randMat(version, k, c, dtype);
      return () => op(x, w, { lo: -0.6, hi: 0.7 });
    },
  };
}

/** Zipformer's convolution module: x [T, 2C], K taps. */
function gluChunkwiseConv1d(name: string, t: number, c: number, k: number): AbCase {
  return {
    name,
    needs: ['shader-f16'],
    build: (version) => {
      const x = randMat(version, t, 2 * c, 'f16');
      const weights = {
        causal: randMat(version, (k + 1) / 2, c, 'f16'),
        causalBias: randMat(version, 1, c, 'f16'),
        weight: randMat(version, k, c, 'f16'),
        bias: randMat(version, 1, c, 'f16'),
        edgeScale: randMat(version, 2 * k, c, 'f16'),
      };
      const call = () => version.lib.gluChunkwiseConv1d(x, weights);
      // Built once here, so a base without the op throws and skips the case.
      call();
      return call;
    },
  };
}

/** A causal depthwise conv over time: x [T, C], taps [K, C]. */
function depthwiseConv1d(
  name: string,
  t: number,
  c: number,
  k: number,
  dtype: 'f32' | 'f16',
): AbCase {
  return {
    name,
    needs: dtype === 'f16' ? ['shader-f16'] : [],
    build: (version) => {
      const x = randMat(version, t, c, dtype);
      const w = randMat(version, k, c, dtype);
      const call = () =>
        version.lib.conv1d(x, w, { kernelSize: k, stride: 1, padLeft: k - 1, groups: c });
      // Built once here: a base without groups refuses the weight, which
      // skips the case.
      call();
      return call;
    },
  };
}

function convTranspose2d(name: string, cIn: number, cOut: number, hw: number): AbCase {
  const k = 2;
  return {
    name,
    needs: ['shader-f16'],
    build: (version) => {
      const x = version.upload(version.rand(cIn * hw * hw), chw(cIn, hw, hw, 'f16'));
      const bits = version.lib.f32ArrayToF16Bits(version.rand(cIn * cOut * k * k)).data;
      const w = version.freeAfterCase(
        version.lib.materialized(
          { elems: cOut * k * k * cIn, dtype: 'f16', dims: [cOut * k * k, cIn] },
          version.lib.uploadF16(
            version.root,
            version.lib.permuteConvTransposeF16(bits, cIn, cOut, k),
          ),
        ),
      );
      const bias = version.upload(version.rand(cOut), { elems: cOut, dtype: 'f16', dims: [cOut] });
      return () => version.lib.convTranspose2d(x, w, bias, { kernelSize: k, stride: k });
    },
  };
}

abSuite('conv', [
  // kind 1: 1×1, hw % 4 = 0 and enough tiles. 8 pixels per thread when hw % 8 = 0.
  conv2d('1×1 (8 px/thread), YOLO26n SplitFuse 32→32 @160²', {
    cIn: 32,
    cOut: 32,
    hw: 160,
    k: 1,
    act: 'silu',
  }),
  conv2d('1×1 (4 px/thread), 64→64 @38²', { cIn: 64, cOut: 64, hw: 38, k: 1 }),
  // kind 3: split-K 1×1, small maps.
  conv2d('1×1 split-K, MobileNetV4 conv_head 960→1280 @1²', {
    cIn: 960,
    cOut: 1280,
    hw: 1,
    k: 1,
    act: 'relu',
  }),
  conv2d('1×1 split-K, YOLO26n cls 80→80 @20²', { cIn: 80, cOut: 80, hw: 20, k: 1 }),
  // kind 4: tiled, 8 or 16 output channels per block.
  conv2d('tiled (8 ch/block), YOLO26n layer1 16→32 k3 s2 @320²', {
    cIn: 16,
    cOut: 32,
    hw: 320,
    k: 3,
    stride: 2,
    act: 'silu',
  }),
  conv2d('tiled (16 ch/block), YOLO26n layer3 64→64 k3 s2 @160²', {
    cIn: 64,
    cOut: 64,
    hw: 160,
    k: 3,
    stride: 2,
    act: 'silu',
  }),
  conv2d('tiled (16 ch/block), YOLO26n layer7 128→256 k3 s2 @40²', {
    cIn: 128,
    cOut: 256,
    hw: 40,
    k: 3,
    stride: 2,
  }),
  // 1×1 with stride 2 can't use the 1×1 kernels, so it lands here.
  conv2d('tiled (16 ch/block), 1×1 stride 2, 64→128 @80²', {
    cIn: 64,
    cOut: 128,
    hw: 80,
    k: 1,
    stride: 2,
  }),
  // kind 0: generic.
  conv2d('generic, YOLO26n layer0 3→16 k3 s2 @640²', {
    cIn: 3,
    cOut: 16,
    hw: 640,
    k: 3,
    stride: 2,
    act: 'silu',
  }),
  conv2d('generic, YOLO26n box head 64→16 k3 @80²', { cIn: 64, cOut: 16, hw: 80, k: 3 }),
  // kind 2: depthwise, 2 columns per thread on wide maps or k ≥ 7.
  conv2d('depthwise (2 cols), YOLO26n head 64ch k3 @80²', {
    cIn: 64,
    cOut: 64,
    hw: 80,
    k: 3,
    depthwise: true,
    act: 'silu',
  }),
  conv2d('depthwise (1 col), MobileNetV4 576ch k5 @14²', {
    cIn: 576,
    cOut: 576,
    hw: 14,
    k: 5,
    depthwise: true,
  }),
  conv2d('depthwise (2 cols), k7 96ch @28²', { cIn: 96, cOut: 96, hw: 28, k: 7, depthwise: true }),
  // Fused residual add (hasAdd).
  conv2d('tiled + fused residual, 64→64 k3 @80²', {
    cIn: 64,
    cOut: 64,
    hw: 80,
    k: 3,
    residual: true,
  }),
  conv2d('1×1 + fused residual, 64→64 @80²', { cIn: 64, cOut: 64, hw: 80, k: 1, residual: true }),
  // EmbeddingGemma 2's two audio subsample convs, 3×3 stride 2 over [frames,
  // mels]: 1→128 on [frames, 128], then 128→32 on [frames / 2, 64]. Both the
  // F32 and F16 files run them in f32. The f16 cases time the f16 conv kernel
  // at these shapes, the model does not run them.
  ...(['f32', 'f16'] as const).flatMap((dtype) => [
    conv2d(`tiled ${dtype} (16 ch/block), EmbeddingGemma 2 conv0 1→128 k3 s2, 1 s`, {
      cIn: 1,
      cOut: 128,
      hw: [100, 128],
      k: 3,
      stride: 2,
      dtype,
    }),
    conv2d(`tiled ${dtype} (16 ch/block), EmbeddingGemma 2 conv0 1→128 k3 s2, 10 s`, {
      cIn: 1,
      cOut: 128,
      hw: [1000, 128],
      k: 3,
      stride: 2,
      dtype,
    }),
    conv2d(`generic ${dtype}, EmbeddingGemma 2 conv1 128→32 k3 s2, 1 s`, {
      cIn: 128,
      cOut: 32,
      hw: [50, 64],
      k: 3,
      stride: 2,
      dtype,
    }),
    conv2d(`tiled ${dtype} (8 ch/block), EmbeddingGemma 2 conv1 128→32 k3 s2, 10 s`, {
      cIn: 128,
      cOut: 32,
      hw: [500, 64],
      k: 3,
      stride: 2,
      dtype,
    }),
  ]),
  // The other f32 routes, at the f16 cases' shapes.
  conv2d('1×1 f32 (8 px/thread), 32→32 @160²', {
    cIn: 32,
    cOut: 32,
    hw: 160,
    k: 1,
    act: 'silu',
    dtype: 'f32',
  }),
  conv2d('1×1 split-K f32, 80→80 @20²', { cIn: 80, cOut: 80, hw: 20, k: 1, dtype: 'f32' }),
  conv2d('depthwise f32 (2 cols), 64ch k3 @80²', {
    cIn: 64,
    cOut: 64,
    hw: 80,
    k: 3,
    depthwise: true,
    act: 'silu',
    dtype: 'f32',
  }),
  conv2d('tiled f32 + fused residual, 64→64 k3 @80²', {
    cIn: 64,
    cOut: 64,
    hw: 80,
    k: 3,
    residual: true,
    dtype: 'f32',
  }),
  {
    name: 'two convs into a cat (copy elided), YOLO26n neck 64+64 @40²',
    needs: ['shader-f16'],
    build: (version) => {
      const x = randHwc4(version, 64, 40, 40);
      const w1 = convWeight(version, 64, 64, 1);
      const w2 = convWeight(version, 64, 64, 3);
      const opts = { stride: 1, groups: 1 };
      return () =>
        version.lib.cat(
          [
            version.lib.conv2d(x, w1, undefined, { ...opts, kernelSize: 1, padding: 0 }),
            version.lib.conv2d(x, w2, undefined, { ...opts, kernelSize: 3, padding: 1 }),
          ],
          0,
        );
    },
  },

  conv1d('conv1d + tanh, Moonshine-tiny stem 1→288 k127 s64', 16000, 1, 288, 127, 64, 'tanh'),
  conv1d('conv1d + gelu, Moonshine-tiny conv2 288→576 k7 s3', 249, 288, 576, 7, 3, 'gelu'),
  conv1d('conv1d, cOut not a multiple of 4, 32→6 k3', 500, 32, 6, 3, 1),
  // Padded or dilated conv1d: the tiled matmul maps each tap to its input frame.
  conv1d(
    'conv1d causal, Moonshine-streaming conv1 320→640 k5 s2, 1 s',
    200,
    320,
    640,
    5,
    2,
    undefined,
    {
      padLeft: 4,
    },
  ),
  conv1d(
    'conv1d causal, Moonshine-streaming conv1 320→640 k5 s2, 15 s',
    3000,
    320,
    640,
    5,
    2,
    undefined,
    {
      padLeft: 4,
    },
  ),
  conv1d(
    'conv1d causal, Moonshine-streaming medium conv2 1240→620 k5 s2',
    1500,
    1240,
    620,
    5,
    2,
    undefined,
    {
      padLeft: 4,
    },
  ),
  conv1d('conv1d same, Higgs conv_in 256→1024 k7, 10 s', 250, 256, 1024, 7, 1, undefined, {
    padLeft: 3,
    padRight: 3,
  }),
  conv1d('conv1d same, Higgs residual 64ch k7, 10 s', 80000, 64, 64, 7, 1, undefined, {
    padLeft: 3,
    padRight: 3,
  }),
  conv1d('conv1d dilated, Higgs residual 64ch k7 d9, 10 s', 80000, 64, 64, 7, 1, undefined, {
    padLeft: 27,
    padRight: 27,
    dilation: 9,
  }),
  conv1d('conv1d, Higgs upsampling 1024→8·512 as 2 taps, 10 s', 250, 1024, 4096, 2, 1, undefined, {
    padLeft: 1,
    padRight: 1,
  }),

  // conv1d with a quantW weight: matmulQuantTiled. Groups of 56 values are 8
  // channels of a k7 conv.
  conv1dQuant('conv1d int8 same, Higgs conv_in 256→1024 k7, 10 s', 250, 256, 1024, 7, 8, 56, {
    padLeft: 3,
    padRight: 3,
  }),
  conv1dQuant('conv1d int8 same, Higgs residual 64ch k7, 10 s', 80000, 64, 64, 7, 8, 56, {
    padLeft: 3,
    padRight: 3,
  }),
  conv1dQuant(
    'conv1d int8 same, groups of 32, Higgs residual 64ch k7, 10 s',
    80000,
    64,
    64,
    7,
    8,
    32,
    {
      padLeft: 3,
      padRight: 3,
    },
  ),
  conv1dQuant(
    'conv1d int8 same f16, Higgs residual 64ch k7, 10 s',
    80000,
    64,
    64,
    7,
    8,
    56,
    { padLeft: 3, padRight: 3 },
    'f16',
  ),
  conv1dQuant('conv1d int4 same, Higgs residual 64ch k7, 10 s', 80000, 64, 64, 7, 4, 56, {
    padLeft: 3,
    padRight: 3,
  }),
  conv1dQuant('conv1d int8 dilated, Higgs residual 64ch k7 d9, 10 s', 80000, 64, 64, 7, 8, 56, {
    padLeft: 27,
    padRight: 27,
    dilation: 9,
  }),
  // Unpadded: the strided loader.
  conv1dQuant('conv1d int8 1×1, Higgs residual 64ch, 10 s', 80000, 64, 64, 1, 8, 8),
  // One output channel pads to 4 columns; the float conv takes the direct kernel.
  conv1d('conv1d same, Higgs output 32→1 k7, 10 s', 240000, 32, 1, 7, 1, undefined, {
    padLeft: 3,
    padRight: 3,
  }),
  conv1dQuant(
    'conv1d int8 same, Higgs output 32→1 k7 as 4 columns, 10 s',
    240000,
    32,
    4,
    7,
    8,
    56,
    {
      padLeft: 3,
      padRight: 3,
    },
  ),
  // ConvTranspose1d with a quantW weight: each column reads its own scale.
  convTransposeQuant('convT int8, Higgs upsampling 1024→512 s8, 10 s', 250, 1024, 512, 8, 8, 32),
  convTransposeQuant(
    'convT int8 f16, Higgs upsampling 1024→512 s8, 10 s',
    250,
    1024,
    512,
    8,
    8,
    32,
    'f16',
  ),
  convTransposeQuant('convT int8, Higgs upsampling 64→32 s3, 10 s', 80000, 64, 32, 3, 8, 32),

  // gluConv1d: the depthwise conv1d kernel with its GLU.
  gluConv1d('gluConv1d, EmbeddingGemma 2 audio 30 s, 1024 channels k5', 750, 1024, 5, 'f32'),
  gluConv1d('gluConv1d f16, EmbeddingGemma 2 audio 30 s', 750, 1024, 5, 'f16'),
  // The same kernel without its GLU: nn.Conv1d with groups.
  depthwiseConv1d(
    'depthwise conv1d, EmbeddingGemma 2 audio 30 s, 1024 channels k5',
    750,
    1024,
    5,
    'f32',
  ),
  depthwiseConv1d('depthwise conv1d f16, EmbeddingGemma 2 audio 30 s', 750, 1024, 5, 'f16'),
  gluChunkwiseConv1d('gluChunkwiseConv1d f16, TinyASR 10 s stack 0', 500, 192, 31),
  gluChunkwiseConv1d('gluChunkwiseConv1d f16, TinyASR 10 s stack 3', 63, 512, 15),

  convTranspose2d('convTranspose2d (paired), YOLO26n-seg proto 64→64 @80²', 64, 64, 80),
  convTranspose2d('convTranspose2d (unpaired), cIn 3 @64²', 3, 8, 64),

  image('maxPool2d k5, YOLO26n SPPF 128ch @20²', 128, 20, (version, x) =>
    version.lib.maxPool2d(x, { kernelSize: 5, stride: 1, padding: 2 }),
  ),
  image('avgPool2d k8, DepthART stage0 12ch @112²', 12, 112, (version, x) =>
    version.lib.avgPool2d(x, { kernelSize: 8 }),
  ),
  image('upsample2d ×2, YOLO26n neck 256ch @20²', 256, 20, (version, x) =>
    version.lib.upsample2d(x, { scale: 2 }),
  ),
  image('resizeBilinear2d alignCorners, DepthART head 48ch @112²→224²', 48, 112, (version, x) =>
    version.lib.resizeBilinear2d(x, { outH: 224, outW: 224 }),
  ),
  image('resizeBilinear2d halfPixel, 3ch @112²→448²', 3, 112, (version, x) =>
    version.lib.resizeBilinear2d(x, { outH: 448, outW: 448, mode: 'halfPixel' }),
  ),
  image('toChw f32, MobileNetV4 960ch @7²', 960, 7, (version, x) => version.lib.toChw(x, 'f32')),
  image('toChw f16, YOLO26n PSA 128ch @20²', 128, 20, (version, x) => version.lib.toChw(x, 'f16')),
  image('pad2d, 64ch @80²', 64, 80, (version, x) => version.lib.pad2d(x, { padH: 1, padW: 1 })),
  {
    // Built once in build, so a base without prelu skips the case.
    name: 'prelu, MediaPipe Hands palm detector 64ch @48²',
    needs: ['shader-f16'],
    build: (version) => {
      const x = randHwc4(version, 64, 48, 48);
      const slope = version.upload(version.rand(64), { elems: 64, dtype: 'f32', dims: [64] });
      version.lib.prelu(x, slope);
      return () => version.lib.prelu(x, slope);
    },
  },
  conv2d('depthwise 3×3 + relu6, MediaPipe Hands landmarks 144ch @28²', {
    cIn: 144,
    cOut: 144,
    hw: 28,
    k: 3,
    depthwise: true,
    act: 'relu6',
  }),
  sameConv2d('depthwise 5×5 stride 2, TF SAME, MediaPipe Hands palm detector 32ch @96²', {
    cIn: 32,
    cOut: 32,
    hw: 96,
    k: 5,
    depthwise: true,
  }),
  sameConv2d('3×3 stride 2, TF SAME, MediaPipe Hands landmarks 3→24ch @224²', {
    cIn: 3,
    cOut: 24,
    hw: 224,
    k: 3,
  }),
  {
    name: 'channelAffine + shift, 96ch @56²',
    needs: ['shader-f16'],
    build: (version) => {
      const x = randHwc4(version, 96, 56, 56);
      const scale = randMat(version, 1, 96);
      const shift = randMat(version, 1, 96);
      return () => version.lib.channelAffine(x, scale, shift);
    },
  },
  {
    name: 'toHwc4 from f32, YOLO26n input 3ch @640²',
    needs: ['shader-f16'],
    build: (version) => {
      const x = version.upload(version.rand(3 * 640 * 640), chw(3, 640, 640));
      return () => version.lib.toHwc4(x);
    },
  },
  {
    name: 'toHwc4 from f16, 96ch @56²',
    needs: ['shader-f16'],
    build: (version) => {
      const x = version.upload(version.rand(96 * 56 * 56), chw(96, 56, 56, 'f16'));
      return () => version.lib.toHwc4(x);
    },
  },
  // The f32 conversions. A base whose hwc4 is f16 only throws, which skips them.
  {
    name: 'toHwc4 f32 to f32, EmbeddingGemma 2 mel frames 1ch @1000×128',
    build: (version) => {
      const x = version.upload(version.rand(1000 * 128), chw(1, 1000, 128));
      const call = () => version.lib.toHwc4(x, 'f32');
      if (call().shape.dtype !== 'f32') throw new Error('toHwc4 stores f16 only');
      return call;
    },
  },
  {
    name: 'toChw f32 from f32, 128ch @20²',
    build: (version) => {
      const x = f32Hwc4(version, 128, 20, 20);
      return () => version.lib.toChw(x, 'f32');
    },
  },
  {
    name: 'toHwc f32, EmbeddingGemma 2 conv1 output 32ch @250×32',
    build: (version) => {
      // A base without the op throws here, which skips the case.
      const { toHwc: op } = version.lib;
      if (typeof op !== 'function') throw new Error('no toHwc op');
      const x = f32Hwc4(version, 32, 250, 32);
      return () => op(x);
    },
  },
]);
