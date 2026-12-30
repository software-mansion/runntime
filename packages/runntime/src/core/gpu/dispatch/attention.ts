/** Dispatch specs for attention and rope (kernels/attention). */

import { MAX_WORKGROUPS_PER_DIM, WORKGROUP_SIZE } from '../../kernels/common.ts';
import { elemFor } from '../../kernels/elem.ts';
import {
  ATTN_ROWS_CHUNK,
  ATTN_ROWS_MAX_CHUNKS,
  attnHandle,
  attnRowsHandle,
  attnRowsSplitHandles,
  createAttnPipeline,
  createAttnRowsMergePipeline,
  createAttnRowsPipeline,
  createAttnRowsSplitPipeline,
  createAttnRowsSubgroupSplitPipeline,
} from '../../kernels/attention/attn.ts';
import {
  ATTN_DECODE_CHUNK,
  ATTN_DECODE_MAX_CHUNKS,
  attnDecodeHandle,
  attnDecodeSplitHandles,
  createAttnDecodeMergePipeline,
  createAttnDecodePipeline,
  createAttnDecodeSplitPipeline,
} from '../../kernels/attention/attnDecode.ts';
import {
  attnFlashHandle,
  attnFlashLanes,
  createAttnFlashPipeline,
} from '../../kernels/attention/attnFlash.ts';
import {
  applyAttentionWeightsHandle,
  createApplyAttentionWeightsPipeline,
  createRelativeAttentionWeightsPipeline,
  relativeAttentionWeightsHandle,
} from '../../kernels/attention/relativeAttention.ts';
import { attnLocalHandle, createAttnLocalPipeline } from '../../kernels/attention/attnLocal.ts';
import { createRopePipeline, ROPE_LAYOUTS, ropeHandle } from '../../kernels/attention/rope.ts';
import { defineSpec, narrow, narrowFloat } from './spec.ts';

type AttnRoute =
  'decode' | 'decodeSplit' | 'batch' | 'rows' | 'rowsSplit' | 'rowsSubgroupSplit' | 'flash';

/** Chunks per row in the split routes. With segments the longest segment
 *  sets the count; the subgroup pair also serves rows below the chunk size
 *  (chunks = 1). */
const rowsChunks = (effKvLen: number): number =>
  Math.max(1, Math.min(ATTN_ROWS_MAX_CHUNKS, Math.ceil(effKvLen / ATTN_ROWS_CHUNK)));

/** Keys the query row of a decode step sees. */
const bandLen = (
  kvLen: number,
  a: { qPosOffset: number; windowLeft: number; windowRight: number },
): number =>
  Math.max(
    0,
    Math.min(a.qPosOffset + a.windowRight, kvLen - 1) +
      1 -
      Math.max(a.qPosOffset - a.windowLeft, 0),
  );

export const attnSpec = defineSpec({
  attrs: (p) => {
    const a = p.attrs as readonly number[];
    return {
      qHeads: a[0]!,
      kvHeads: a[1]!,
      headDim: a[2]!,
      windowLeft: a[3]!,
      windowRight: a[4]!,
      qPosOffset: a[5]!,
      hasSinks: a[6]!,
      hasSegs: a[7] ?? 0,
      maxSegment: a[8] ?? 0,
      qkvPacked: a[9] ?? 0,
      scale: a[10]!,
      keyBias: a[11] === 1 ? { start: a[12]!, end: a[13]!, value: a[14]! } : undefined,
    };
  },
  cfg: (node, attrs, ctx) => {
    const qLen = node.pending!.inputs[0]!.shape.dims![0]!;
    const kvLen = attrs.qkvPacked === 1 ? qLen : node.pending!.inputs[1]!.shape.dims![0]!;
    const effKvLen =
      attrs.hasSegs === 1 && attrs.maxSegment > 0 ? Math.min(attrs.maxSegment, kvLen) : kvLen;
    const f16 = node.shape.dtype === 'f16';
    const rowHeads = qLen * attrs.qHeads;
    // The split routes need a scratch slot per (row, head, chunk). When that
    // buffer would pass the binding limit, the plain rows kernel runs instead.
    const splitBytes = rowHeads * rowsChunks(effKvLen) * (2 + attrs.headDim) * 4;
    const splitFits = splitBytes <= ctx.root.device.limits.maxStorageBufferBindingSize;
    let route: AttnRoute;
    if (qLen === 1) {
      route = bandLen(kvLen, attrs) > ATTN_DECODE_CHUNK ? 'decodeSplit' : 'decode';
    } else if (ctx.subgroupsOk && attnFlashLanes(attrs.headDim) > 0) {
      route = 'flash';
    } else if (Math.ceil(rowHeads / WORKGROUP_SIZE) > MAX_WORKGROUPS_PER_DIM) {
      if (attrs.headDim > 128) {
        throw new Error(
          `sdpa: ${rowHeads} row-heads at headDim ${attrs.headDim} need the batch kernel, which stops at 128`,
        );
      }
      route = 'batch';
    } else if (!f16 && ctx.subgroupsOk && rowHeads <= MAX_WORKGROUPS_PER_DIM && splitFits) {
      route = 'rowsSubgroupSplit';
    } else if (!f16 && effKvLen > ATTN_ROWS_CHUNK && splitFits) {
      route = 'rowsSplit';
    } else {
      route = 'rows';
    }
    // qPosOffset, kvLen and the scale ride the uniform; only the route depends
    // on the first two.
    return {
      qHeads: attrs.qHeads,
      kvHeads: attrs.kvHeads,
      headDim: attrs.headDim,
      windowLeft: attrs.windowLeft,
      windowRight: attrs.windowRight,
      hasSinks: attrs.hasSinks,
      hasSegs: attrs.hasSegs,
      qkvPacked: attrs.qkvPacked,
      hasKeyBias: attrs.keyBias ? 1 : 0,
      route,
    };
  },
  pipeline: (root, dtype, cfg) => {
    const elem = elemFor(dtype);
    switch (cfg.route) {
      case 'decode':
        return { route: cfg.route, main: createAttnDecodePipeline(root, cfg, elem) };
      case 'decodeSplit':
        return {
          route: cfg.route,
          partial: createAttnDecodeSplitPipeline(root, cfg, elem),
          merge: createAttnDecodeMergePipeline(root, cfg, elem),
        };
      case 'batch':
        return { route: cfg.route, main: createAttnPipeline(root, cfg, elem) };
      case 'rows':
        return { route: cfg.route, main: createAttnRowsPipeline(root, cfg, elem) };
      case 'flash':
        return { route: cfg.route, main: createAttnFlashPipeline(root, cfg, elem) };
      case 'rowsSplit':
        return {
          route: cfg.route,
          partial: createAttnRowsSplitPipeline(root, cfg, elem),
          merge: createAttnRowsMergePipeline(root, cfg, elem),
        };
      case 'rowsSubgroupSplit':
        return {
          route: cfg.route,
          partial: createAttnRowsSubgroupSplitPipeline(root, cfg, elem),
          merge: createAttnRowsMergePipeline(root, cfg, elem),
        };
    }
  },
  encode: ({ node, attrs, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    const elem = elemFor(dtype);
    const packed = attrs.qkvPacked === 1;
    const qLen = node.pending!.inputs[0]!.shape.dims![0]!;
    const kvLen = packed ? qLen : node.pending!.inputs[1]!.shape.dims![0]!;
    const effKvLen =
      attrs.hasSegs === 1 && attrs.maxSegment > 0 ? Math.min(attrs.maxSegment, kvLen) : kvLen;
    const q = narrowFloat(inputs[0]!, dtype);
    const k = packed ? q : narrowFloat(inputs[1]!, dtype);
    const v = packed ? q : narrowFloat(inputs[2]!, dtype);
    const optBase = packed ? 1 : 3;
    const sinks = attrs.hasSinks === 1 ? narrow(inputs[optBase]!, 'f32') : undefined;
    const segs = attrs.hasSegs === 1 ? narrow(inputs[optBase + attrs.hasSinks]!, 'f32') : undefined;
    const args = {
      qLen,
      kvLen,
      qPosOffset: attrs.qPosOffset,
      qHeads: attrs.qHeads,
      kvHeads: attrs.kvHeads,
      headDim: attrs.headDim,
      scale: attrs.scale,
      keyBias: attrs.keyBias,
    };
    const bufs = { q, k, v, out: narrowFloat(out, dtype), sinks, segs, dummyF32: ctx.dummy('f32') };
    switch (pipeline.route) {
      case 'decode':
        return [attnDecodeHandle(ctx.root, pipeline.main, args, bufs, elem)];
      case 'decodeSplit': {
        const chunks = Math.min(
          ATTN_DECODE_MAX_CHUNKS,
          Math.ceil(bandLen(kvLen, attrs) / ATTN_DECODE_CHUNK),
        );
        const partials = ctx.scratch(
          'attnDecodeSplit',
          attrs.qHeads * ATTN_DECODE_MAX_CHUNKS * (2 + attrs.headDim),
        );
        return attnDecodeSplitHandles(
          ctx.root,
          pipeline.partial,
          pipeline.merge,
          { ...args, chunks },
          { ...bufs, partials },
          elem,
        );
      }
      case 'batch':
        return [attnHandle(ctx.root, pipeline.main, args, bufs, elem)];
      case 'rows':
        return [attnRowsHandle(ctx.root, pipeline.main, args, bufs, elem)];
      case 'flash':
        return [attnFlashHandle(ctx.root, pipeline.main, args, bufs, elem)];
      case 'rowsSplit':
      case 'rowsSubgroupSplit': {
        const chunks = rowsChunks(effKvLen);
        const partials = ctx.scratch(
          'attnRowsSplit',
          qLen * attrs.qHeads * chunks * (2 + attrs.headDim),
        );
        return attnRowsSplitHandles(
          ctx.root,
          pipeline.partial,
          pipeline.merge,
          { ...args, chunks, subgroup: pipeline.route === 'rowsSubgroupSplit' },
          { ...bufs, partials },
          elem,
        );
      }
    }
  },
});

export const localAttentionSpec = defineSpec({
  attrs: (p) => {
    const [heads, headDim, window, kScale, softcap, qScaleSoftplus] = p.attrs as [
      number,
      number,
      number,
      number,
      number,
      number?,
    ];
    return { heads, headDim, window, kScale, softcap, qScaleSoftplus };
  },
  cfg: (_node, attrs) => ({
    heads: attrs.heads,
    headDim: attrs.headDim,
    window: attrs.window,
    softplus: attrs.qScaleSoftplus !== undefined,
  }),
  pipeline: (root, dtype, cfg) => createAttnLocalPipeline(root, cfg, elemFor(dtype)),
  encode: ({ node, attrs, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    const [rows] = node.shape.dims as [number, number];
    return [
      attnLocalHandle(
        ctx.root,
        pipeline,
        {
          rows,
          heads: attrs.heads,
          kScale: attrs.kScale,
          softcap: attrs.softcap,
          qScaleSoftplus: attrs.qScaleSoftplus ?? 0,
        },
        {
          qkv: narrowFloat(inputs[0]!, dtype),
          rel: narrow(inputs[1]!, 'f32'),
          qScale: narrow(inputs[2]!, 'f32'),
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const ropeSpec = defineSpec({
  attrs: (p) => {
    const [headDim, srcStart, , layout, ropesPerHead] = p.attrs as [
      number,
      number,
      number,
      number,
      number,
    ];
    return { headDim, srcStart, layout: ROPE_LAYOUTS[layout]!, ropesPerHead };
  },
  cfg: (node, attrs) => ({
    cols: node.shape.dims![1]!,
    headDim: attrs.headDim,
    layout: attrs.layout,
    ropesPerHead: attrs.ropesPerHead,
    srcStart: attrs.srcStart,
    srcCols: node.pending!.inputs[0]!.shape.dims![1]!,
  }),
  pipeline: (root, dtype, cfg) => createRopePipeline(root, cfg, elemFor(dtype)),
  encode: ({ node, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    const [rows, cols] = node.shape.dims as [number, number];
    return [
      ropeHandle(
        ctx.root,
        pipeline,
        { rows, cols },
        {
          x: narrowFloat(inputs[0]!, dtype),
          cos: narrow(inputs[1]!, 'f32'),
          sin: narrow(inputs[2]!, 'f32'),
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const relativeAttentionWeightsSpec = defineSpec({
  attrs: (p) => {
    const [heads, queryDim, positionDim] = p.attrs as readonly number[];
    return { heads: heads!, queryDim: queryDim!, positionDim: positionDim! };
  },
  cfg: () => undefined,
  pipeline: (root, dtype) => createRelativeAttentionWeightsPipeline(root, elemFor(dtype)),
  encode: ({ node, attrs, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    return [
      relativeAttentionWeightsHandle(
        ctx.root,
        pipeline,
        { frames: node.shape.dims![1]!, ...attrs },
        {
          x: narrowFloat(inputs[0]!, dtype),
          positions: narrowFloat(inputs[1]!, dtype),
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});

export const applyAttentionWeightsSpec = defineSpec({
  attrs: (p) => ({ heads: p.attrs![0]! }),
  cfg: () => undefined,
  pipeline: (root, dtype) => createApplyAttentionWeightsPipeline(root, elemFor(dtype)),
  encode: ({ node, attrs, pipeline, inputs, out, ctx }) => {
    const dtype = node.shape.dtype;
    const [frames, cols] = node.shape.dims as [number, number];
    return [
      applyAttentionWeightsHandle(
        ctx.root,
        pipeline,
        { frames, heads: attrs.heads, valueDim: cols / attrs.heads },
        {
          weights: narrowFloat(inputs[0]!, dtype),
          v: narrowFloat(inputs[1]!, dtype),
          out: narrowFloat(out, dtype),
        },
        elemFor(dtype),
      ),
    ];
  },
});
