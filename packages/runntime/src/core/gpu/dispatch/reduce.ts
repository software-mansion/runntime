/** Dispatch specs for the row reductions (kernels/reduce). */

import { elemFor } from '../../kernels/elem.ts';
import { createSoftmaxPipeline, softmaxHandle } from '../../kernels/reduce/softmax.ts';
import { createMeanPipeline, meanHandle } from '../../kernels/reduce/reduce.ts';
import { createLayerNormPipeline, layerNormHandle } from '../../kernels/reduce/layerNorm.ts';
import { biasNormHandle, createBiasNormPipeline } from '../../kernels/reduce/biasNorm.ts';
import { createPoolRowsPipeline, poolRowsHandle } from '../../kernels/reduce/poolRows.ts';
import { createRmsNormPipeline, rmsNormHandle } from '../../kernels/reduce/rmsNorm.ts';
import { createTopkSelectPipeline, topkSelectHandle } from '../../kernels/reduce/topkSelect.ts';
import { createLogitStatsPipeline, logitStatsHandle } from '../../kernels/reduce/logitStats.ts';
import { defineSpec, floatDtype, narrow, narrowFloat } from './spec.ts';

export const softmaxSpec = defineSpec({
  attrs: (p) => {
    const [masked, windowLeft, windowRight] = p.attrs as readonly number[];
    if (windowLeft === undefined || windowRight === undefined) {
      throw new Error('dispatch: softmax attrs need [masked, windowLeft, windowRight]');
    }
    return { masked: masked === 1, windowLeft, windowRight };
  },
  // vec4 depends only on cols % 4, so a new width never builds a pipeline.
  cfg: (node, _attrs, ctx) => ({
    vec4: node.shape.dims![1]! % 4 === 0,
    subgroups: ctx.subgroupsOk,
  }),
  pipeline: (root, dtype, cfg) =>
    createSoftmaxPipeline(root, elemFor(dtype), cfg.vec4, cfg.subgroups),
  encode: ({ node, attrs, cfg, pipeline, inputs, out, ctx }) => {
    const [rows, cols] = node.shape.dims as [number, number];
    const dtype = node.shape.dtype;
    const { masked, windowLeft, windowRight } = attrs;
    return [
      softmaxHandle(
        ctx.root,
        pipeline,
        {
          rows,
          cols,
          vec4: cfg.vec4,
          subgroups: cfg.subgroups,
          mask: masked ? { windowLeft, windowRight } : undefined,
        },
        {
          x: narrowFloat(inputs[0]!, dtype),
          segs: masked ? narrow(inputs[1]!, 'f32') : ctx.dummy('f32'),
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const meanSpec = defineSpec({
  attrs: () => undefined,
  cfg: () => undefined,
  pipeline: (root, dtype) => createMeanPipeline(root, elemFor(dtype)),
  encode: ({ node, pipeline, inputs, out, ctx }) => {
    const [rows, cols] = node.pending!.inputs[0]!.shape.dims as [number, number];
    const dtype = node.shape.dtype;
    return [
      meanHandle(
        ctx.root,
        pipeline,
        rows,
        cols,
        { x: narrowFloat(inputs[0]!, dtype), out: narrowFloat(out, dtype) },
        elemFor(dtype),
      ),
    ];
  },
});

export const layerNormSpec = defineSpec({
  attrs: (p) => ({ eps: p.scalar!, hasBias: p.inputs.length > 2 }),
  cfg: () => undefined,
  pipeline: (root, dtype) => createLayerNormPipeline(root, elemFor(dtype)),
  encode: ({ node, attrs, pipeline, inputs, out, ctx }) => {
    // An hwc4 image is one row per pixel: the op lets in whole channel blocks only.
    const cols = node.shape.dims![node.shape.layout === 'hwc4' ? 0 : 1]!;
    const rows = node.shape.elems / cols;
    const dtype = node.shape.dtype;
    const bias = attrs.hasBias ? narrowFloat(inputs[2]!, dtype) : ctx.dummy(floatDtype(dtype));
    return [
      layerNormHandle(
        ctx.root,
        pipeline,
        { rows, cols, eps: attrs.eps, hasBias: attrs.hasBias ? 1 : 0 },
        {
          x: narrowFloat(inputs[0]!, dtype),
          weight: narrowFloat(inputs[1]!, dtype),
          bias,
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const rmsNormSpec = defineSpec({
  attrs: (p) => {
    const [group, outScale, normScale, qHeads, kvHeads] = p.attrs as readonly number[];
    return {
      eps: p.scalar!,
      group: group!,
      outScale: outScale!,
      normScale: normScale!,
      qHeads: qHeads!,
      kvHeads: kvHeads!,
    };
  },
  cfg: (_node, attrs, ctx) => ({
    vec4: attrs.group % 4 === 0,
    subgroups: ctx.subgroupsOk,
    qkv: attrs.kvHeads > 0,
  }),
  pipeline: (root, dtype, cfg) =>
    createRmsNormPipeline(root, elemFor(dtype), cfg.vec4, cfg.subgroups, cfg.qkv),
  encode: ({ node, attrs, cfg, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    // Inputs: x, weight, then the residual and kWeight when given.
    const { qkv } = cfg;
    const hasResidual = inputs.length > (qkv ? 3 : 2);
    const dummy = ctx.dummy(floatDtype(dtype));
    return [
      rmsNormHandle(
        ctx.root,
        pipeline,
        {
          rows: node.shape.elems / attrs.group,
          cols: attrs.group,
          eps: attrs.eps,
          weightLen: node.pending!.inputs[1]!.shape.elems,
          hasResidual: hasResidual ? 1 : 0,
          outScale: attrs.outScale,
          normScale: attrs.normScale,
          rowGroups: qkv ? node.shape.dims![1]! / attrs.group : 0,
          qGroups: attrs.qHeads,
          kGroups: attrs.kvHeads,
          vec4: cfg.vec4,
          subgroups: cfg.subgroups,
          qkv,
        },
        {
          x: narrowFloat(inputs[0]!, dtype),
          weight: narrowFloat(inputs[1]!, dtype),
          residual: hasResidual ? narrowFloat(inputs[2]!, dtype) : dummy,
          kWeight: qkv ? narrowFloat(inputs[inputs.length - 1]!, dtype) : dummy,
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const biasNormSpec = defineSpec({
  attrs: () => undefined,
  cfg: (node) => ({ bypass: node.pending!.inputs.length > 3 }),
  pipeline: (root, dtype, cfg) => createBiasNormPipeline(root, elemFor(dtype), cfg.bypass),
  encode: ({ node, cfg, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    const [rows, cols] = node.shape.dims as [number, number];
    const { bypass } = cfg;
    const dummy = ctx.dummy(floatDtype(dtype));
    return [
      biasNormHandle(
        ctx.root,
        pipeline,
        { rows, cols, bypass },
        {
          x: narrowFloat(inputs[0]!, dtype),
          bias: narrowFloat(inputs[1]!, dtype),
          logScale: narrowFloat(inputs[2]!, dtype),
          original: bypass ? narrowFloat(inputs[3]!, dtype) : dummy,
          bypassScale: bypass ? narrowFloat(inputs[4]!, dtype) : dummy,
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const poolRowsSpec = defineSpec({
  attrs: () => undefined,
  cfg: () => undefined,
  pipeline: (root, dtype) => createPoolRowsPipeline(root, elemFor(dtype)),
  encode: ({ node, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    const [x, weights] = node.pending!.inputs;
    const [rows, cols] = x!.shape.dims as [number, number];
    return [
      poolRowsHandle(
        ctx.root,
        pipeline,
        { rows, cols, run: weights!.shape.elems },
        {
          x: narrowFloat(inputs[0]!, dtype),
          weights: narrowFloat(inputs[1]!, dtype),
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const topkSpec = defineSpec({
  attrs: () => undefined,
  cfg: (node) => ({ inF16: node.pending!.inputs[0]!.shape.dtype === 'f16' }),
  pipeline: (root, _dtype, cfg) =>
    createTopkSelectPipeline(root, elemFor(cfg.inF16 ? 'f16' : 'f32')),
  encode: ({ node, pipeline, inputs, out, ctx }) => {
    const input = node.pending!.inputs[0]!.shape;
    const [tokens, experts] = input.dims as [number, number];
    return [
      topkSelectHandle(
        ctx.root,
        pipeline,
        { tokens, experts },
        { logits: narrowFloat(inputs[0]!, input.dtype), out: narrow(out, 'f32') },
        elemFor(input.dtype),
      ),
    ];
  },
});

export const logitStatsSpec = defineSpec({
  attrs: (p) => {
    const [blocks, block, argmaxCols, guided, weight, held] = p.attrs as [
      number,
      number,
      number,
      number,
      number,
      number,
    ];
    return { blocks, block, argmaxCols, guided, weight, held };
  },
  cfg: (node, attrs) => ({
    blocks: attrs.blocks,
    block: attrs.block,
    argmaxCols: attrs.argmaxCols,
    guided: attrs.guided,
    held: attrs.held,
    inDtype: node.pending!.inputs[0]!.shape.dtype,
  }),
  pipeline: (root, _dtype, cfg) => createLogitStatsPipeline(root, cfg, elemFor(cfg.inDtype)),
  encode: ({ node, attrs, cfg, pipeline, inputs, out, ctx }) => {
    const [rows, cols] = node.pending!.inputs[0]!.shape.dims as [number, number];
    return [
      logitStatsHandle(
        ctx.root,
        pipeline,
        { rows, rowStride: cols, blocks: attrs.blocks, weight: attrs.weight },
        {
          x: narrowFloat(inputs[0]!, cfg.inDtype),
          guide: attrs.guided === 1 ? narrowFloat(inputs[1]!, cfg.inDtype) : undefined,
          // After the guide, when there is one; pipelines without held never read the filler.
          held: attrs.held === 1 ? narrow(inputs[1 + attrs.guided]!, 'f32') : ctx.dummy('f32'),
          out: narrow(out, 'f32'),
        },
        elemFor(cfg.inDtype),
      ),
    ];
  },
});
