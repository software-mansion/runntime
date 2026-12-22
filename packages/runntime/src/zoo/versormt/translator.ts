/** versorMT translator: encode once, then a beam search with every beam in
 *  one decoder step per token. Each step reads the logits back and the CPU
 *  picks the beams.
 *
 *  The rope tables and the self-attention caches are allocated once and
 *  written in place, so calls run one at a time. */

import type { TgpuRoot } from 'typegpu';
import {
  evalValues,
  gpuExecutor,
  RunntimeError,
  slice,
  tensor,
  add,
  gatherRowsFrom,
  logitStats,
  reshape,
  topk,
  type Value,
} from '../../core/internal.ts';
import { ropeTables } from '../shared/rope.ts';
import { BeamSearch, topFromBlocks, topFromLogits } from './beam.ts';
import { ROPE_THETA, type SelfKV, type VersorMT } from './model.ts';

export interface TranslateResult {
  /** Target token ids, without <s> and </s>. */
  ids: number[];
  timings: { encodeMs: number; decodeMs: number; steps: number };
}

export interface Translator {
  /** Source ids (SentencePiece, no <s> or </s>) in language `src` to target
   *  ids in `tgt`. Sources past maxLength tokens are cut. */
  translate(ids: readonly number[], src: string, tgt: string): Promise<TranslateResult>;
  dispose(): void;
}

/** Most vocabulary columns one topk thread scans. */
const MAX_TOPK_BLOCK = 256;

/** The largest divisor of vocab up to MAX_TOPK_BLOCK. */
function topkBlock(vocab: number): number {
  for (let b = MAX_TOPK_BLOCK; b > 1; b--) if (vocab % b === 0) return b;
  return 1;
}

export function createTranslator(model: VersorMT, root: TgpuRoot): Translator {
  const { cfg } = model;
  const { beam, dModel, maxLength, languages, vocabSize } = cfg;
  const headDim = dModel / cfg.heads;
  // bos stays a float in every checkpoint, so it gives the model's float width.
  const dtype = model.bos.shape.dtype === 'f16' ? 'f16' : 'f32';
  const ex = gpuExecutor(root);
  const act = (data: Float32Array, dims: [number, number]) =>
    tensor(root, data, { elems: data.length, dtype, dims });

  const rope = ropeTables(maxLength, headDim, ROPE_THETA);
  const encCos = tensor(root, rope.cos, [maxLength, headDim]);
  const encSin = tensor(root, rope.sin, [maxLength, headDim]);
  // Position t's row once per beam, rows [t·beam, (t + 1)·beam).
  const perBeam = (table: Float32Array) => {
    const out = new Float32Array(maxLength * beam * headDim);
    for (let t = 0; t < maxLength; t++) {
      const row = table.subarray(t * headDim, (t + 1) * headDim);
      for (let b = 0; b < beam; b++) out.set(row, (t * beam + b) * headDim);
    }
    return out;
  };
  const decCos = tensor(root, perBeam(rope.cos), [maxLength * beam, headDim]);
  const decSin = tensor(root, perBeam(rope.sin), [maxLength * beam, headDim]);
  const block = topkBlock(vocabSize);
  const blocks = vocabSize / block;
  // Flat index of each block's first logit, added to topk's ids within the
  // block.
  const blockStarts = tensor(
    root,
    Float32Array.from({ length: beam * blocks * beam }, (_, i) => Math.floor(i / beam) * block),
    [beam * blocks, beam],
  );
  const empty = new Float32Array(maxLength * beam * dModel);
  const caches: SelfKV[] = model.decoder.items.map(() => ({
    k: act(empty, [maxLength, beam * dModel]),
    v: act(empty, [maxLength, beam * dModel]),
  }));

  const run = async (
    ids: readonly number[],
    src: string,
    tgt: string,
  ): Promise<TranslateResult> => {
    const x = languages.indexOf(src);
    const y = languages.indexOf(tgt);
    if (x < 0 || y < 0) {
      throw new RunntimeError(
        'INVALID_ARGUMENT',
        `language must be one of ${languages}, got ${src} -> ${tgt}`,
      );
    }
    if (ids.length === 0) throw new RunntimeError('INVALID_ARGUMENT', 'the source has no tokens');
    const source = ids.slice(0, maxLength);
    const n = source.length;

    await model.buildOutputTable(root);
    const t0 = performance.now();
    const emb = act(model.embed(source), [n, cfg.embeddingDim]);
    try {
      const memory = model.encode(emb, x, y, slice(encCos, 0, 0, n), slice(encSin, 0, 0, n));
      const cross = model.crossKV(memory, y);
      evalValues(
        cross.flatMap((c) => [c.k, c.v]),
        ex,
      );
      const encodeMs = performance.now() - t0;
      try {
        return await decode(cross, encodeMs);
      } finally {
        release(cross);
      }
    } finally {
      // Not before a readback: in a warm-up the encoder's submit waits for
      // its pipelines to compile, and reads emb when it runs.
      emb.buffer.destroy();
      // Each source length leaves its own set of buffers in the pool.
      ex.trim();
    }
  };

  const decode = async (
    cross: readonly { k: Value; v: Value }[],
    encodeMs: number,
  ): Promise<TranslateResult> => {
    const t1 = performance.now();
    const search = new BeamSearch(cfg);
    let pick: number[] | undefined;
    let step = 0;
    for (; step < maxLength - 1 && !search.finished; step++) {
      // This step's uploads, destroyed once its readback has resolved: the
      // submits that read them have run by then.
      const uploads: Value[] = [];
      const upload = (v: Value) => {
        uploads.push(v);
        return v;
      };
      let outputs: Value[] = [];
      try {
        if (pick && pick.some((p, b) => p !== b)) {
          const order = model.reorderIndex(pick, step);
          const idx = upload(tensor(root, order, [order.length, 1]));
          evalValues(model.reorder(caches, idx), ex);
        }
        const tokens = search.tokens;
        const stepEmb = upload(act(model.embed(tokens), [beam, cfg.embeddingDim]));
        const bosRows = tokens.includes(cfg.bos)
          ? upload(
              act(
                Float32Array.from(tokens, (t) => (t === cfg.bos ? 1 : 0)),
                [beam, 1],
              ),
            )
          : undefined;
        const logits = model.stepLogits(
          stepEmb,
          bosRows,
          slice(decCos, 0, step * beam, (step + 1) * beam),
          slice(decSin, 0, step * beam, (step + 1) * beam),
          caches,
          cross,
          step,
        );
        // The beam needs only each beam's top k. topk scans a row per thread,
        // so it runs per block of the vocabulary, and the CPU merges the
        // blocks' candidates. logitStats gives the best token's
        // log-probability, which fixes the log-sum-exp. The logits stay on the
        // GPU for a beam whose merge a banned token could change.
        const local = topk(reshape(logits, [beam * blocks, block]), beam);
        const flatIds = add(slice(local, 1, 0, beam), blockStarts);
        const values = gatherRowsFrom(
          reshape(logits, [beam * vocabSize, 1]),
          reshape(flatIds, [beam * blocks * beam, 1]),
        );
        const stats = logitStats(logits, { blocks: 1, block: vocabSize, argmaxCols: vocabSize });
        outputs = [flatIds, values, stats, logits];
        const read = ex.readbackManyOnSubmit([flatIds, values, stats]);
        evalValues(outputs, ex);
        const [idData, valueData, statsData] = await read;
        const perRow = blocks * beam;
        const merged = Array.from({ length: beam }, (_, r) =>
          topFromBlocks(
            idData!.subarray(r * perRow, (r + 1) * perRow),
            valueData!.subarray(r * perRow, (r + 1) * perRow),
            statsData![2 * r + 1]!,
            r * vocabSize,
            beam,
            search.bannedAt(r),
          ),
        );
        const full = merged.includes(undefined)
          ? await ex.readback(logits.buffer, logits.shape)
          : undefined;
        pick = search.advance(
          (r, banned) =>
            merged[r] ??
            topFromLogits(full!.subarray(r * vocabSize, (r + 1) * vocabSize), beam, banned),
        );
      } finally {
        for (const v of outputs) v.dispose();
        for (const v of uploads) v.buffer.destroy();
      }
    }
    return {
      ids: search.result(),
      timings: { encodeMs, decodeMs: performance.now() - t1, steps: step },
    };
  };

  const release = (cross: readonly { k: Value; v: Value }[]) => {
    for (const { k, v } of cross) {
      for (const value of [k, v]) {
        ex.releaseOutput(value.buffer, value.shape);
        value.markReleased();
      }
    }
  };

  let inFlight: Promise<unknown> = Promise.resolve();
  let disposed = false;
  return {
    translate: (ids, src, tgt) => {
      if (disposed) {
        return Promise.reject(new RunntimeError('RESOURCE_DISPOSED', 'translator is disposed'));
      }
      const job = inFlight.then(() => run(ids, src, tgt));
      inFlight = job.catch(() => undefined);
      return job;
    },
    dispose: () => {
      disposed = true;
      for (const v of [
        encCos,
        encSin,
        decCos,
        decSin,
        blockStarts,
        ...caches.flatMap((c) => [c.k, c.v]),
      ]) {
        v.buffer.destroy();
      }
      ex.dispose();
    },
  };
}
