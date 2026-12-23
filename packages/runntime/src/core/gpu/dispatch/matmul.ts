/** Dispatch specs for the matmul family (kernels/matmul). */

import { elemFor } from '../../kernels/elem.ts';
import {
  ARGMAX_SPLIT,
  argmaxDotPartialHandle,
  argmaxDotReduceHandle,
  createArgmaxDotPipeline,
  createArgmaxDotReducePipeline,
} from '../../kernels/matmul/argmaxDot.ts';
import {
  createMatmulPipeline,
  createMatmulTiledPipeline,
  getMatmulAccum,
  MATMUL_TILED_MIN_M,
  matmulHandle,
  matmulTiledHandle,
} from '../../kernels/matmul/matmul.ts';
import {
  createMatmulGemvPipeline,
  createMatmulGemvVec4Pipeline,
  createMatmulSmallMPipeline,
  MATMUL_SMALL_M_MAX_ROWS,
  matmulGemvHandle,
  matmulGemvVec4Eligible,
  matmulGemvVec4Handle,
  matmulSmallMHandle,
} from '../../kernels/matmul/matmulGemv.ts';
import {
  createMatmulGatherPipeline,
  matmulGatherHandle,
} from '../../kernels/matmul/matmulGather.ts';
import {
  createMoeDownPipeline,
  createMoeUpPipeline,
  moeDownHandle,
  moeUpHandle,
} from '../../kernels/matmul/moeQuantW.ts';
import {
  createMatmulQuantWPipeline,
  MATMUL_QUANT_ROW_MIN_GROUPS,
  matmulQuantArgmaxHandle,
  matmulQuantWHandle,
} from '../../kernels/matmul/matmulQuantW.ts';
import {
  createMatmulQuantTiledPipeline,
  matmulQuantTiledEligible,
  matmulQuantTiledHandle,
} from '../../kernels/matmul/matmulQuantTiled.ts';
import {
  createMatmulTiledVec4Pipeline,
  matmulTiledVec4Eligible,
  matmulTiledVec4Handle,
} from '../../kernels/matmul/matmulTiledVec4.ts';
import type { PendingOp, Value } from '../../graph/value.ts';
import { defineSpec, narrow, narrowFloat } from './spec.ts';

type MatmulRoute = 'plain' | 'gemv' | 'gemvVec4' | 'smallm' | 'tiled' | 'tiledVec4';

function smallMEligible(m: number, n: number, subgroupsOk: boolean): boolean {
  return subgroupsOk && m >= 4 && m % 4 === 0 && m <= MATMUL_SMALL_M_MAX_ROWS && n % 4 === 0;
}

/** From this N, a few rows have enough tiles to fill the GPU, so they take
 *  the tiled kernel over smallm. */
const TILED_MIN_N_FEW_ROWS = 1024;

export const matmulSpec = defineSpec({
  attrs: (p) => {
    const [hasBias, hasAdd, act, baseRow, hasBaseRow] = p.attrs as [
      number,
      number,
      number,
      number,
      number,
    ];
    return { hasBias, hasAdd, act: act ?? 0, baseRow: baseRow ?? 0, isView: hasBaseRow === 1 };
  },
  cfg: (node, attrs, ctx) => {
    const [m, k] = node.pending!.inputs[0]!.shape.dims as [number, number];
    const n = node.shape.dims![1]!;
    const f16 = node.shape.dtype === 'f16';
    let route: MatmulRoute = 'plain';
    if (!attrs.isView) {
      const tiledOk = m >= MATMUL_TILED_MIN_M && matmulTiledVec4Eligible(k, n);
      if (smallMEligible(m, n, ctx.subgroupsOk) && !(tiledOk && n >= TILED_MIN_N_FEW_ROWS)) {
        route = 'smallm';
      } else if (m === 1 && matmulGemvVec4Eligible(n)) {
        // Only the vec4 single-row kernel folds an activation.
        route = 'gemvVec4';
      } else if (m === 1 && attrs.act === 0) {
        route = 'gemv';
      } else if (tiledOk) route = 'tiledVec4';
      else if (!f16 && m >= MATMUL_TILED_MIN_M) route = 'tiled';
    }
    return {
      k,
      n,
      hasBias: attrs.hasBias,
      hasAdd: attrs.hasAdd,
      act: attrs.act,
      // Switching accumulation compiles a new pipeline, so it is part of the key.
      accum: f16 ? getMatmulAccum() : 0,
      hasBaseRow: attrs.isView ? 1 : 0,
      route,
    };
  },
  pipeline: (root, dtype, cfg) => {
    const elem = elemFor(dtype);
    switch (cfg.route) {
      case 'smallm':
        return createMatmulSmallMPipeline(root, cfg, elem);
      case 'gemv':
        return createMatmulGemvPipeline(root, cfg, elem);
      case 'gemvVec4':
        return createMatmulGemvVec4Pipeline(root, cfg, elem);
      case 'tiled':
        return createMatmulTiledPipeline(root, cfg);
      case 'tiledVec4':
        return createMatmulTiledVec4Pipeline(root, cfg, elem);
      case 'plain':
        return createMatmulPipeline(root, cfg, elem);
    }
  },
  encode: ({ node, attrs, cfg, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    const m = node.pending!.inputs[0]!.shape.dims![0]!;
    const n = cfg.n;
    const biasAt = 2;
    const addendAt = attrs.hasBias === 1 ? 3 : 2;
    const buffers = {
      a: narrowFloat(inputs[0]!, dtype),
      b: narrowFloat(inputs[1]!, dtype),
      bias: attrs.hasBias === 1 ? narrowFloat(inputs[biasAt]!, dtype) : undefined,
      addend: attrs.hasAdd === 1 ? narrowFloat(inputs[addendAt]!, dtype) : undefined,
      out: narrowFloat(out, dtype),
    };
    const elem = elemFor(dtype);
    switch (cfg.route) {
      case 'smallm':
        return [matmulSmallMHandle(ctx.root, pipeline, m, n, buffers, elem)];
      case 'gemv':
        return [matmulGemvHandle(ctx.root, pipeline, n, buffers, elem)];
      case 'gemvVec4':
        return [matmulGemvVec4Handle(ctx.root, pipeline, n, buffers, elem)];
      case 'tiled':
        return [matmulTiledHandle(ctx.root, pipeline, m, n, buffers)];
      case 'tiledVec4':
        return [matmulTiledVec4Handle(ctx.root, pipeline, m, n, buffers, elem)];
      case 'plain':
        return [matmulHandle(ctx.root, pipeline, m, n, buffers, elem, attrs.baseRow)];
    }
  },
});

/** From this many output values (M·N) a whole quantW weight takes
 *  matmulQuantTiled. Below it the tiled kernel has too few 32×32 tiles to fill
 *  the GPU, and matmulQuantW, which splits K across lanes, is faster. Measured
 *  on an Apple M4 Pro for N from 384 to 2048. */
const QUANT_TILED_MIN_OUTPUTS = 48 * 1024;

/** And from this many rows, one full row tile of matmulQuantTiled. With fewer
 *  a wide N alone passes QUANT_TILED_MIN_OUTPUTS, and each tile computes
 *  mostly empty rows: [1,2048]×[2048,131072] is 4.8× slower tiled. */
const QUANT_TILED_MIN_ROWS = 32;

export const matmulQuantWSpec = defineSpec({
  attrs: (p) => {
    const [baseRow, scaleBase, bits, groupSize, hasBias, hasAdd, act] = p.attrs as [
      number,
      number,
      number,
      number,
      number,
      number,
      number,
    ];
    return { baseRow, scaleBase, bits, groupSize, hasBias, hasAdd, act };
  },
  cfg: (node, attrs) => {
    const [m, k] = node.pending!.inputs[0]!.shape.dims as [number, number];
    const n = node.shape.dims![1]!;
    const rows = node.pending!.inputs[1]!.shape.dims![0]!;
    // Expert views stay on matmulQuantW whatever m.
    const whole = attrs.baseRow === 0 && attrs.scaleBase === 0 && rows === k;
    const tiled =
      whole &&
      m >= QUANT_TILED_MIN_ROWS &&
      m * n >= QUANT_TILED_MIN_OUTPUTS &&
      matmulQuantTiledEligible(k, n, attrs.groupSize);
    // The one-row kernel of matmulQuantW. One row of int8 is faster on the
    // kernel for a few rows.
    const oneRow =
      whole && m === 1 && attrs.bits === 4 && k / attrs.groupSize >= MATMUL_QUANT_ROW_MIN_GROUPS;
    return {
      k,
      n,
      bits: attrs.bits,
      groupSize: attrs.groupSize,
      hasBias: attrs.hasBias,
      hasAdd: attrs.hasAdd,
      act: attrs.act,
      tiled: tiled ? 1 : 0,
      oneRow: oneRow ? 1 : 0,
    };
  },
  pipeline: (root, dtype, cfg) =>
    cfg.tiled
      ? createMatmulQuantTiledPipeline(root, cfg, elemFor(dtype))
      : createMatmulQuantWPipeline(root, cfg, elemFor(dtype)),
  encode: ({ node, attrs, cfg, pipeline, inputs, out, ctx }) => {
    const m = node.pending!.inputs[0]!.shape.dims![0]!;
    const dtype = node.shape.dtype;
    const elem = elemFor(dtype);
    const addendAt = attrs.hasBias === 1 ? 4 : 3;
    const buffers = {
      a: narrowFloat(inputs[0]!, dtype),
      w: narrow(inputs[1]!, 'u32'),
      scales: narrow(inputs[2]!, 'f32'),
      bias: attrs.hasBias === 1 ? narrowFloat(inputs[3]!, dtype) : undefined,
      addend: attrs.hasAdd === 1 ? narrowFloat(inputs[addendAt]!, dtype) : undefined,
      out: narrowFloat(out, dtype),
    };
    if (cfg.tiled) {
      return [matmulQuantTiledHandle(ctx.root, pipeline, m, cfg.n, buffers, elem)];
    }
    return [
      matmulQuantWHandle(
        ctx.root,
        pipeline,
        { m, n: cfg.n, baseRow: attrs.baseRow, scaleBase: attrs.scaleBase },
        buffers,
        elem,
      ),
    ];
  },
});

const moeAttrs = (p: PendingOp) => {
  const [bits, groupSize] = p.attrs as [number, number];
  return { bits, groupSize };
};

/** k from the activations, n the weight's columns. */
const moeUpCfg = (node: Value, attrs: ReturnType<typeof moeAttrs>) => ({
  k: node.pending!.inputs[0]!.shape.dims![1]!,
  n: node.pending!.inputs[2]!.shape.dims![1]!,
  ...attrs,
});

/** moeDown's activations are glu and lin side by side, 2K wide. */
const moeDownCfg = (node: Value, attrs: ReturnType<typeof moeAttrs>) => ({
  ...moeUpCfg(node, attrs),
  k: node.pending!.inputs[0]!.shape.dims![1]! / 2,
});

export const moeUpSpec = defineSpec({
  attrs: moeAttrs,
  cfg: moeUpCfg,
  pipeline: (root, _dtype, cfg) => createMoeUpPipeline(root, cfg),
  encode: ({ node, cfg, pipeline, inputs, out, ctx }) => [
    moeUpHandle(
      ctx.root,
      pipeline,
      { tokens: node.pending!.inputs[0]!.shape.dims![0]!, n: cfg.n },
      {
        x: narrow(inputs[0]!, 'f32'),
        route: narrow(inputs[1]!, 'f32'),
        w: narrow(inputs[2]!, 'u32'),
        scales: narrow(inputs[3]!, 'f32'),
        bias: narrow(inputs[4]!, 'f32'),
        out: narrow(out, 'f32'),
      },
    ),
  ],
});

export const moeDownSpec = defineSpec({
  attrs: moeAttrs,
  cfg: moeDownCfg,
  pipeline: (root, _dtype, cfg) => createMoeDownPipeline(root, cfg),
  encode: ({ node, cfg, pipeline, inputs, out, ctx }) => [
    moeDownHandle(
      ctx.root,
      pipeline,
      { tokens: node.shape.dims![0]!, n: cfg.n },
      {
        act: narrow(inputs[0]!, 'f32'),
        route: narrow(inputs[1]!, 'f32'),
        w: narrow(inputs[2]!, 'u32'),
        scales: narrow(inputs[3]!, 'f32'),
        bias: narrow(inputs[4]!, 'f32'),
        residual: narrow(inputs[5]!, 'f32'),
        out: narrow(out, 'f32'),
      },
    ),
  ],
});

export const matmulGatherSpec = defineSpec({
  attrs: () => undefined,
  cfg: (node) => ({
    k: node.pending!.inputs[0]!.shape.dims![1]!,
    n: node.shape.dims![1]!,
  }),
  pipeline: (root, dtype, cfg) => createMatmulGatherPipeline(root, cfg, elemFor(dtype)),
  encode: ({ node, cfg, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    return [
      matmulGatherHandle(
        ctx.root,
        pipeline,
        { m: node.pending!.inputs[0]!.shape.dims![0]!, n: cfg.n },
        {
          a: narrowFloat(inputs[0]!, dtype),
          w: narrowFloat(inputs[1]!, dtype),
          bias: narrowFloat(inputs[2]!, dtype),
          expertIdx: narrow(inputs[3]!, 'f32'),
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const argmaxDotSpec = defineSpec({
  // A quantW weight's bits and group size, 0 for a float weight.
  attrs: (p) => {
    const [bits = 0, groupSize = 0] = (p.attrs ?? []) as readonly number[];
    return { bits, groupSize };
  },
  cfg: (node, attrs) => {
    const [rows, cols] = node.pending!.inputs[0]!.shape.dims as [number, number];
    return {
      // K of a quantW weight. A float weight's rows travel in a uniform.
      k: attrs.bits === 0 ? 0 : rows,
      cols,
      inF16: node.pending!.inputs[1]!.shape.dtype === 'f16',
      hasBias: attrs.bits === 0 && node.pending!.inputs.length > 2 ? 1 : 0,
      bits: attrs.bits,
      groupSize: attrs.groupSize,
    };
  },
  pipeline: (root, _dtype, cfg) => {
    const elem = elemFor(cfg.inF16 ? 'f16' : 'f32');
    const reduce = createArgmaxDotReducePipeline(root);
    if (cfg.bits === 0) {
      return {
        quant: false as const,
        partial: createArgmaxDotPipeline(root, { cols: cfg.cols, hasBias: cfg.hasBias }, elem),
        reduce,
      };
    }
    // The one-row matmul over the [K, V] weight, keeping the best column.
    const { k, cols: n, bits, groupSize } = cfg;
    return {
      quant: true as const,
      partial: createMatmulQuantWPipeline(
        root,
        { k, n, bits, groupSize, hasBias: 0, hasAdd: 0, oneRow: 1, argmax: 1 },
        elem,
      ),
      reduce,
    };
  },
  encode: ({ node, pipeline, inputs, out, ctx }) => {
    const partials = ctx.scratch('argmaxDot', ARGMAX_SPLIT * 2);
    const reduce = argmaxDotReduceHandle(ctx.root, pipeline.reduce, {
      partials,
      out: narrow(out, 'f32'),
    });
    if (pipeline.quant) {
      const dtype = node.pending!.inputs[1]!.shape.dtype;
      return [
        matmulQuantArgmaxHandle(
          ctx.root,
          pipeline.partial,
          {
            a: narrowFloat(inputs[1]!, dtype),
            w: narrow(inputs[0]!, 'u32'),
            scales: narrow(inputs[2]!, 'f32'),
            partials,
          },
          elemFor(dtype),
        ),
        reduce,
      ];
    }
    const w = node.pending!.inputs[0]!.shape;
    return [
      argmaxDotPartialHandle(
        ctx.root,
        pipeline.partial,
        w.dims![0]!,
        {
          w: narrowFloat(inputs[0]!, w.dtype),
          x: narrowFloat(inputs[1]!, w.dtype),
          bias: inputs[2] && narrow(inputs[2], 'f32'),
          partials,
        },
        elemFor(w.dtype),
      ),
      reduce,
    ];
  },
});
