/** Dispatch specs for the convolution kernels (kernels/conv). */

import { type Elem, elemFor } from '../../kernels/elem.ts';
import {
  conv1dHandle,
  conv1dLoadA,
  conv1dScales,
  convTransposeScales,
  createConv1dPipeline,
} from '../../kernels/conv/conv1d.ts';
import {
  createDepthwiseConv1dPipeline,
  depthwiseConv1dHandle,
} from '../../kernels/conv/depthwiseConv1d.ts';
import {
  createGluChunkwiseConv1dPipeline,
  gluChunkwiseConv1dHandle,
} from '../../kernels/conv/gluChunkwiseConv1d.ts';
import {
  createMatmulQuantTiledPipeline,
  matmulQuantTiledHandle,
  matmulQuantTiledLayout,
} from '../../kernels/matmul/matmulQuantTiled.ts';
import {
  createMatmulTiledVec4Pipeline,
  matmulTiledVec4Eligible,
  matmulTiledVec4Handle,
} from '../../kernels/matmul/matmulTiledVec4.ts';
import {
  convTranspose2dHandle,
  createConvTranspose2dPipeline,
} from '../../kernels/conv/convTranspose2d.ts';
import {
  channelAffineHwc4Handle,
  conv1x1Kind,
  conv1x1Unroll,
  conv2dHwc4Handle,
  convTiledBlocks,
  copyChHwc4Handle,
  createAvgPool2dHwc4Pipeline,
  createChannelAffineHwc4Pipeline,
  createConv2dHwc4Pipeline,
  createCopyChHwc4Pipeline,
  createMaxPool2dHwc4Pipeline,
  createPad2dHwc4Pipeline,
  createPreluHwc4Pipeline,
  createResizeBilinearHwc4Pipeline,
  createToChwPipeline,
  createToHwc4Pipeline,
  createUpsample2dHwc4Pipeline,
  createWinogradPipelines,
  depthwiseCols,
  directCols,
  moveHwc4Handle,
  preluHwc4Handle,
  resizeBilinearHwc4Handle,
  small1x1Lanes,
  toChwHandle,
  toHwc4Handle,
  winogradHandles,
  winogradPlaneElems,
} from '../../kernels/conv/hwc4.ts';
import { defineSpec, floatDtype, narrow, narrowFloat } from './spec.ts';

/** The scale reader of a quantW conv1d: where the torch weight of a Conv1d,
 *  or of a ConvTranspose1d when transposedKernel is set, has its scales. */
function quantConvScales(
  elem: Elem,
  cfg: { cIn: number; cOut: number; kernel: number; groupSize: number; transposedKernel: number },
) {
  const layout = matmulQuantTiledLayout(elem);
  const { cIn, cOut, kernel, groupSize, transposedKernel } = cfg;
  if (transposedKernel === 0) return conv1dScales({ cIn, kernel, groupSize, n: cOut }, layout);
  // The ConvTranspose1d's stride, not this conv's.
  const stride = transposedKernel / kernel;
  return convTransposeScales(
    { cIn, out: cOut / stride, kernel: transposedKernel, stride, groupSize },
    layout,
  );
}

export const conv1dSpec = defineSpec({
  attrs: (p) => {
    const [
      kernel,
      stride,
      padLeft,
      padRight,
      hasBias,
      act,
      dilation,
      bits,
      groupSize,
      transposedKernel,
    ] = p.attrs as [number, number, number, number, number, number, number, number, number, number];
    return {
      kernel,
      stride,
      padLeft,
      padRight,
      hasBias,
      act,
      dilation,
      bits,
      groupSize,
      transposedKernel,
    };
  },
  cfg: (node, attrs) => {
    const cIn = node.pending!.inputs[0]!.shape.dims![1]!;
    const cOut = node.shape.dims![1]!;
    // An output frame reads kernel·cIn inputs, so the conv runs as a tiled
    // matmul: matmulQuantTiled for a quantW weight, matmulTiledVec4
    // otherwise. Unpadded and undilated, those inputs are contiguous;
    // otherwise conv1dLoadA finds each tap's input frame.
    const gemm =
      attrs.bits > 0 || (cIn % 4 === 0 && matmulTiledVec4Eligible(attrs.kernel * cIn, cOut));
    const mapped = attrs.padLeft > 0 || attrs.padRight > 0 || attrs.dilation > 1;
    return {
      kernel: attrs.kernel,
      stride: attrs.stride,
      dilation: attrs.dilation,
      cIn,
      cOut,
      padLeft: attrs.padLeft,
      hasBias: attrs.hasBias,
      act: attrs.act,
      gemm: gemm ? (mapped ? 2 : 1) : 0,
      bits: attrs.bits,
      groupSize: attrs.groupSize,
      transposedKernel: attrs.transposedKernel,
    };
  },
  pipeline: (root, dtype, cfg) =>
    cfg.bits > 0
      ? createMatmulQuantTiledPipeline(
          root,
          {
            k: cfg.kernel * cfg.cIn,
            n: cfg.cOut,
            bits: cfg.bits,
            groupSize: cfg.groupSize,
            hasBias: cfg.hasBias,
            hasAdd: 0,
            act: cfg.act,
            aStride: cfg.stride * cfg.cIn,
          },
          elemFor(dtype),
          cfg.gemm === 2
            ? conv1dLoadA(elemFor(dtype), cfg, matmulQuantTiledLayout(elemFor(dtype)))
            : undefined,
          quantConvScales(elemFor(dtype), cfg),
        )
      : cfg.gemm
        ? createMatmulTiledVec4Pipeline(
            root,
            {
              k: cfg.kernel * cfg.cIn,
              n: cfg.cOut,
              hasBias: cfg.hasBias,
              hasAdd: 0,
              act: cfg.act,
              aStride: cfg.stride * cfg.cIn,
            },
            elemFor(dtype),
            cfg.gemm === 2 ? conv1dLoadA(elemFor(dtype), cfg) : undefined,
          )
        : createConv1dPipeline(root, cfg, elemFor(dtype)),
  encode: ({ node, attrs, cfg, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    const tIn = node.pending!.inputs[0]!.shape.dims![0]!;
    const [tOut, cOut] = node.shape.dims as [number, number];
    const quant = cfg.bits > 0;
    const bias = attrs.hasBias === 1 ? narrowFloat(inputs[quant ? 3 : 2]!, dtype) : undefined;
    if (quant) {
      return [
        matmulQuantTiledHandle(
          ctx.root,
          pipeline,
          tOut,
          cOut,
          {
            a: narrowFloat(inputs[0]!, dtype),
            w: narrow(inputs[1]!, 'u32'),
            scales: narrow(inputs[2]!, 'f32'),
            bias,
            out: narrowFloat(out, dtype),
          },
          elemFor(dtype),
          tIn,
        ),
      ];
    }
    if (cfg.gemm) {
      return [
        matmulTiledVec4Handle(
          ctx.root,
          pipeline,
          tOut,
          cOut,
          {
            a: narrowFloat(inputs[0]!, dtype),
            b: narrowFloat(inputs[1]!, dtype),
            bias,
            out: narrowFloat(out, dtype),
          },
          elemFor(dtype),
          tIn,
        ),
      ];
    }
    return [
      conv1dHandle(
        ctx.root,
        pipeline,
        { tIn, tOut, cOut },
        {
          x: narrowFloat(inputs[0]!, dtype),
          w: narrowFloat(inputs[1]!, dtype),
          bias,
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const gluConv1dSpec = defineSpec({
  attrs: (p) => {
    const [kernel, lo, hi] = p.attrs as [number, number, number];
    return { kernel, lo, hi };
  },
  cfg: () => undefined,
  pipeline: (root, dtype) => createDepthwiseConv1dPipeline(root, elemFor(dtype), true),
  encode: ({ node, attrs, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    const [rows, channels] = node.shape.dims as [number, number];
    const { kernel, lo, hi } = attrs;
    return [
      depthwiseConv1dHandle(
        ctx.root,
        pipeline,
        { rows, channels, kernel, glu: { lo, hi } },
        {
          x: narrowFloat(inputs[0]!, dtype),
          w: narrowFloat(inputs[1]!, dtype),
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const depthwiseConv1dSpec = defineSpec({
  attrs: (p) => ({ kernel: p.attrs![0]! }),
  cfg: () => undefined,
  pipeline: (root, dtype) => createDepthwiseConv1dPipeline(root, elemFor(dtype), false),
  encode: ({ node, attrs, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    const [rows, channels] = node.shape.dims as [number, number];
    return [
      depthwiseConv1dHandle(
        ctx.root,
        pipeline,
        { rows, channels, kernel: attrs.kernel },
        {
          x: narrowFloat(inputs[0]!, dtype),
          w: narrowFloat(inputs[1]!, dtype),
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const gluChunkwiseConv1dSpec = defineSpec({
  attrs: (p) => ({ kernel: p.attrs![0]! }),
  cfg: () => undefined,
  pipeline: (root, dtype) => createGluChunkwiseConv1dPipeline(root, elemFor(dtype)),
  encode: ({ node, attrs, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    const [rows, channels] = node.shape.dims as [number, number];
    return [
      gluChunkwiseConv1dHandle(
        ctx.root,
        pipeline,
        { rows, channels, kernel: attrs.kernel },
        {
          x: narrowFloat(inputs[0]!, dtype),
          causal: narrowFloat(inputs[1]!, dtype),
          causalBias: narrowFloat(inputs[2]!, dtype),
          weight: narrowFloat(inputs[3]!, dtype),
          bias: narrowFloat(inputs[4]!, dtype),
          edgeScale: narrowFloat(inputs[5]!, dtype),
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const convTranspose2dSpec = defineSpec({
  attrs: (p) => {
    const [k, hasBias] = p.attrs as [number, number];
    return { k, hasBias };
  },
  cfg: (node, attrs) => ({
    cIn: node.pending!.inputs[0]!.shape.dims![0]!,
    cOut: node.shape.dims![0]!,
    k: attrs.k,
    hasBias: attrs.hasBias,
  }),
  pipeline: (root, dtype, cfg) => createConvTranspose2dPipeline(root, cfg, elemFor(dtype)),
  encode: ({ node, attrs, cfg, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    const [, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    return [
      convTranspose2dHandle(
        ctx.root,
        pipeline,
        cfg,
        { h, w },
        {
          x: narrowFloat(inputs[0]!, dtype),
          w: narrow(inputs[1]!, 'f16'),
          bias: attrs.hasBias === 1 ? narrowFloat(inputs[2]!, dtype) : ctx.dummy(floatDtype(dtype)),
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

// hwc4 family: the convs and the CHW conversions run f32 or f16, the rest f16 only.

function holderBlocks(
  pOut: number,
  extras: { outElems?: number; outBase?: number } | undefined,
): { outC4?: number; outOffB?: number } {
  return {
    outC4: extras?.outElems !== undefined ? extras.outElems / (4 * pOut) : undefined,
    outOffB: extras?.outBase !== undefined ? extras.outBase / (4 * pOut) : undefined,
  };
}

export const conv2dHwc4Spec = defineSpec({
  attrs: (p) => {
    const [
      kH,
      kW,
      strideH,
      padTop,
      groups,
      hasBias,
      hasAct,
      winograd,
      padBottom,
      padLeft,
      padRight,
      strideW,
    ] = p.attrs as [
      number,
      number,
      number,
      number,
      number,
      number,
      number,
      number,
      number,
      number,
      number,
      number,
    ];
    return {
      kH,
      kW,
      strideH,
      strideW,
      padTop,
      padBottom,
      padLeft,
      padRight,
      groups,
      hasBias,
      hasAct: hasAct ?? 0,
      winograd,
    };
  },
  cfg: (node, attrs, _ctx, extras) => {
    const [cIn, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    const pixels = h * w;
    const cOut = node.shape.dims![0]!;
    const is1x1 =
      attrs.kH === 1 &&
      attrs.kW === 1 &&
      attrs.strideH === 1 &&
      attrs.strideW === 1 &&
      attrs.padTop + attrs.padBottom + attrs.padLeft + attrs.padRight === 0 &&
      attrs.groups === 1;
    const kind1x1 = is1x1 ? conv1x1Kind(pixels, cOut) : 0;
    const oneByOne = kind1x1 === 1;
    const [, hOut, wOut] = node.shape.dims as [number, number, number];
    const bmb =
      kind1x1 === 0 && attrs.groups === 1
        ? convTiledBlocks(cOut, hOut * wOut, cIn * attrs.kH * attrs.kW)
        : 0;
    const depthwise = attrs.groups !== 1;
    const pxT = oneByOne && pixels % 8 === 0 ? 8 : 4;
    const kind =
      attrs.winograd === 1 ? 5 : bmb > 0 ? 4 : kind1x1 !== 0 ? kind1x1 : depthwise ? 2 : 0;
    return {
      cIn,
      cOut,
      kH: attrs.kH,
      kW: attrs.kW,
      strideH: attrs.strideH,
      strideW: attrs.strideW,
      padTop: attrs.padTop,
      padBottom: attrs.padBottom,
      padLeft: attrs.padLeft,
      padRight: attrs.padRight,
      hasBias: attrs.hasBias,
      hasAct: attrs.hasAct,
      hasAdd: extras?.addend !== undefined ? 1 : 0,
      kind,
      pxT,
      kU: oneByOne ? conv1x1Unroll(Math.ceil(cIn / 4), (pixels / pxT) * Math.ceil(cOut / 4)) : 0,
      ks: kind1x1 === 3 ? small1x1Lanes(cIn) : 0,
      dwCols: depthwise ? depthwiseCols(attrs.kW, wOut) : 0,
      cols: kind === 0 ? directCols(Math.ceil(cOut / 4), hOut, wOut) : 0,
      bmb,
    };
  },
  pipeline: (root, dtype, cfg) =>
    cfg.kind === 5
      ? createWinogradPipelines(root, cfg)
      : createConv2dHwc4Pipeline(root, cfg, elemFor(dtype)),
  encode: ({ node, attrs, cfg, pipeline, inputs, out, extras, ctx }) => {
    const [, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    const pOut = node.shape.dims![1]! * node.shape.dims![2]!;
    const args = { h, w, ...holderBlocks(pOut, extras) };
    if ('mul' in pipeline) {
      // f32 scratch holds the f16 planes, two values per element.
      return winogradHandles(ctx.root, pipeline, cfg, args, {
        x: narrow(inputs[0]!, 'f16'),
        w: narrow(inputs[1]!, 'f16'),
        bias: attrs.hasBias === 1 ? narrow(inputs[2]!, 'f16') : ctx.dummy('f16'),
        res: extras?.addend !== undefined ? narrow(extras.addend, 'f16') : ctx.dummy('f16'),
        out: narrow(out, 'f16'),
        planesIn: ctx.scratch('winogradIn', winogradPlaneElems(h, w, cfg.cIn) / 2),
        planesOut: ctx.scratch('winogradOut', winogradPlaneElems(h, w, cfg.cOut) / 2),
      });
    }
    const dtype = floatDtype(node.shape.dtype);
    const buffers = {
      x: narrow(inputs[0]!, dtype),
      w: narrow(inputs[1]!, dtype),
      bias: attrs.hasBias === 1 ? narrow(inputs[2]!, dtype) : ctx.dummy(dtype),
      res: extras?.addend !== undefined ? narrow(extras.addend, dtype) : ctx.dummy(dtype),
      out: narrow(out, dtype),
    };
    return [conv2dHwc4Handle(ctx.root, pipeline, cfg, args, buffers, elemFor(dtype))];
  },
});

export const maxPool2dHwc4Spec = defineSpec({
  attrs: (p) => {
    const [kernelSize, stride, padding] = p.attrs as [number, number, number];
    return { kernelSize, stride, padding };
  },
  cfg: (_node, attrs) => attrs,
  pipeline: (root, _dtype, cfg) => createMaxPool2dHwc4Pipeline(root, cfg),
  encode: ({ node, pipeline, inputs, out, extras, ctx }) => {
    const [c, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    const pOut = node.shape.dims![1]! * node.shape.dims![2]!;
    return [
      moveHwc4Handle(
        ctx.root,
        pipeline,
        'maxPool2d_hwc4',
        { c, h, w, outElems: node.shape.elems, ...holderBlocks(pOut, extras) },
        { x: narrow(inputs[0]!, 'f16'), out: narrow(out, 'f16') },
      ),
    ];
  },
});

export const upsample2dHwc4Spec = defineSpec({
  attrs: (p) => ({ scale: p.attrs![0]! }),
  cfg: (_node, attrs) => attrs,
  pipeline: (root, _dtype, cfg) => createUpsample2dHwc4Pipeline(root, cfg),
  encode: ({ node, pipeline, inputs, out, extras, ctx }) => {
    const [c, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    const pOut = node.shape.dims![1]! * node.shape.dims![2]!;
    return [
      moveHwc4Handle(
        ctx.root,
        pipeline,
        'upsample2d_hwc4',
        { c, h, w, outElems: node.shape.elems, ...holderBlocks(pOut, extras) },
        { x: narrow(inputs[0]!, 'f16'), out: narrow(out, 'f16') },
      ),
    ];
  },
});

export const avgPool2dHwc4Spec = defineSpec({
  attrs: (p) => {
    const [kernelSize, stride] = p.attrs as [number, number];
    return { kernelSize, stride };
  },
  cfg: (_node, attrs) => attrs,
  pipeline: (root, _dtype, cfg) => createAvgPool2dHwc4Pipeline(root, cfg),
  encode: ({ node, pipeline, inputs, out, extras, ctx }) => {
    const [c, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    const pOut = node.shape.dims![1]! * node.shape.dims![2]!;
    return [
      moveHwc4Handle(
        ctx.root,
        pipeline,
        'avgPool2d_hwc4',
        { c, h, w, outElems: node.shape.elems, ...holderBlocks(pOut, extras) },
        { x: narrow(inputs[0]!, 'f16'), out: narrow(out, 'f16') },
      ),
    ];
  },
});

export const pad2dHwc4Spec = defineSpec({
  attrs: (p) => {
    const [padH, padW] = p.attrs as [number, number];
    return { padH, padW };
  },
  cfg: (_node, attrs) => attrs,
  pipeline: (root, _dtype, cfg) => createPad2dHwc4Pipeline(root, cfg),
  encode: ({ node, pipeline, inputs, out, extras, ctx }) => {
    const [c, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    const pOut = node.shape.dims![1]! * node.shape.dims![2]!;
    return [
      moveHwc4Handle(
        ctx.root,
        pipeline,
        'pad2d_hwc4',
        { c, h, w, outElems: node.shape.elems, ...holderBlocks(pOut, extras) },
        { x: narrow(inputs[0]!, 'f16'), out: narrow(out, 'f16') },
      ),
    ];
  },
});

export const resizeBilinearHwc4Spec = defineSpec({
  attrs: (p) => {
    const [outH, outW, alignCorners] = p.attrs as [number, number, number];
    return { outH, outW, alignCorners };
  },
  cfg: (_node, attrs) => ({ alignCorners: attrs.alignCorners }),
  pipeline: (root, _dtype, cfg) => createResizeBilinearHwc4Pipeline(root, cfg),
  encode: ({ node, attrs, pipeline, inputs, out, ctx }) => {
    const [c, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    return [
      resizeBilinearHwc4Handle(
        ctx.root,
        pipeline,
        { c, h, w, outH: attrs.outH, outW: attrs.outW, alignCorners: attrs.alignCorners === 1 },
        { x: narrow(inputs[0]!, 'f16'), out: narrow(out, 'f16') },
      ),
    ];
  },
});

export const channelAffineHwc4Spec = defineSpec({
  attrs: (p) => ({ hasShift: p.attrs![0]! === 1 }),
  cfg: (_node, attrs) => ({ hasShift: attrs.hasShift ? 1 : 0 }),
  pipeline: (root, _dtype, cfg) => createChannelAffineHwc4Pipeline(root, cfg),
  encode: ({ node, attrs, pipeline, inputs, out, ctx }) => {
    const [c, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    return [
      channelAffineHwc4Handle(
        ctx.root,
        pipeline,
        { c, h, w },
        {
          x: narrow(inputs[0]!, 'f16'),
          scale: narrow(inputs[1]!, 'f32'),
          shift: attrs.hasShift ? narrow(inputs[2]!, 'f32') : ctx.dummy('f32'),
          out: narrow(out, 'f16'),
        },
      ),
    ];
  },
});

export const preluHwc4Spec = defineSpec({
  attrs: () => undefined,
  cfg: () => undefined,
  pipeline: (root) => createPreluHwc4Pipeline(root),
  encode: ({ node, pipeline, inputs, out, ctx }) => {
    const [c, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    return [
      preluHwc4Handle(
        ctx.root,
        pipeline,
        { c, h, w },
        {
          x: narrow(inputs[0]!, 'f16'),
          slope: narrow(inputs[1]!, 'f32'),
          out: narrow(out, 'f16'),
        },
      ),
    ];
  },
});

export const concatChannelsHwc4Spec = defineSpec({
  attrs: () => undefined,
  cfg: () => undefined,
  pipeline: (root) => createCopyChHwc4Pipeline(root),
  encode: ({ node, pipeline, inputs, out, ctx }) => {
    const [ca, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    const cb = node.pending!.inputs[1]!.shape.dims![0]!;
    const pElems = h * w;
    const dstC4 = Math.ceil(node.shape.dims![0]! / 4);
    const outBuf = narrow(out, 'f16');
    return [
      copyChHwc4Handle(
        ctx.root,
        pipeline,
        { pElems, srcC4: ca / 4, dstC4, srcOffB: 0, dstOffB: 0, nB: ca / 4 },
        { x: narrow(inputs[0]!, 'f16'), out: outBuf },
      ),
      copyChHwc4Handle(
        ctx.root,
        pipeline,
        { pElems, srcC4: cb / 4, dstC4, srcOffB: 0, dstOffB: ca / 4, nB: cb / 4 },
        { x: narrow(inputs[1]!, 'f16'), out: outBuf },
      ),
    ];
  },
});

export const sliceChannelsHwc4Spec = defineSpec({
  attrs: (p) => {
    const [start, end] = p.attrs as [number, number];
    return { start, end };
  },
  cfg: () => undefined,
  pipeline: (root) => createCopyChHwc4Pipeline(root),
  encode: ({ node, attrs, pipeline, inputs, out, extras, ctx }) => {
    const [c, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    const nB = (attrs.end - attrs.start) / 4;
    const pElems = h * w;
    const holder = holderBlocks(pElems, extras);
    return [
      copyChHwc4Handle(
        ctx.root,
        pipeline,
        {
          pElems,
          srcC4: Math.ceil(c / 4),
          dstC4: holder.outC4 ?? nB,
          srcOffB: attrs.start / 4,
          dstOffB: holder.outOffB ?? 0,
          nB,
        },
        { x: narrow(inputs[0]!, 'f16'), out: narrow(out, 'f16') },
      ),
    ];
  },
});

export const toHwc4Spec = defineSpec({
  attrs: () => undefined,
  cfg: (node) => ({ from: floatDtype(node.pending!.inputs[0]!.shape.dtype) }),
  pipeline: (root, dtype, cfg) => createToHwc4Pipeline(root, cfg.from, floatDtype(dtype)),
  encode: ({ node, cfg, pipeline, inputs, out, ctx }) => {
    const dtype = floatDtype(node.shape.dtype);
    const [c, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    return [
      toHwc4Handle(
        ctx.root,
        pipeline,
        { src: cfg.from, dst: dtype },
        { c, h, w },
        { x: narrow(inputs[0]!, cfg.from), out: narrow(out, dtype) },
      ),
    ];
  },
});

export const toChwSpec = defineSpec({
  attrs: () => undefined,
  cfg: (node) => ({ from: floatDtype(node.pending!.inputs[0]!.shape.dtype) }),
  pipeline: (root, dtype, cfg) => createToChwPipeline(root, cfg.from, floatDtype(dtype)),
  encode: ({ node, cfg, pipeline, inputs, out, ctx }) => {
    const dtype = floatDtype(node.shape.dtype);
    const [c, h, w] = node.pending!.inputs[0]!.shape.dims as [number, number, number];
    return [
      toChwHandle(
        ctx.root,
        pipeline,
        { src: cfg.from, dst: dtype },
        { c, h, w },
        { x: narrow(inputs[0]!, cfg.from), out: narrow(out, dtype) },
      ),
    ];
  },
});
