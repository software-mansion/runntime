/** Gemma 4 greedy generation on one context: a prompt goes in whole, then a
 *  token at a time.
 *
 *  The embedding table and the per-layer table are read by row on the CPU:
 *  a forward uploads the rows of the tokens it adds. */

import type { TgpuRoot } from 'typegpu';
import {
  f16ToF32,
  gpuExecutor,
  tensor,
  toArray,
  type LazyTensor,
  type Value,
} from '../../core/internal.ts';
import { checkpointMismatch } from '../errors.ts';
import type { Gemma4Context, Gemma4Model } from './model.ts';

/** A row of a table by token id, times the table's scale. */
export type TableRow = (id: number) => Float32Array;

/** Reads a [rows, width] table of the checkpoint into memory: int4 with a
 *  scale per group as `runntime quantize` stores it, or f32. Throws
 *  CHECKPOINT_MISMATCH for a table stored any other way. */
export async function tableRows(table: LazyTensor, scale = 1): Promise<TableRow> {
  const width = table.shape[1]!;
  if (table.kind === 'quant' && table.bits === 4) {
    const [packed, scales] = await Promise.all([table.packed(), table.scales()]);
    const groups = width / table.groupSize;
    const groupScales =
      scales instanceof Uint16Array
        ? (id: number) => f16ToF32(scales.subarray(id * groups, (id + 1) * groups))
        : (id: number) => scales.subarray(id * groups, (id + 1) * groups);
    return (id) => {
      const s = groupScales(id);
      // The row's first byte, as a plain number: the per-layer table is
      // past 2^31 values.
      const at = (id * width) / 2;
      const out = new Float32Array(width);
      for (let c = 0; c < width; c++) {
        // Two values a byte, the first in the low nibble, 4-bit two's complement.
        const nibble = (packed[at + (c >> 1)]! >> ((c & 1) * 4)) & 15;
        out[c] = ((nibble ^ 8) - 8) * s[Math.floor(c / table.groupSize)]! * scale;
      }
      return out;
    };
  }
  if (table.kind === 'file' && table.dtype === 'F32') {
    const data = await table.f32();
    return (id) => data.subarray(id * width, (id + 1) * width).map((x) => x * scale);
  }
  const stored = table.kind === 'quant' ? `int${table.bits}` : table.dtype;
  throw checkpointMismatch('gemma4 checkpoint', `a table is ${stored}, expected int4 or F32`);
}

/** The two tables a forward reads rows of. */
export interface Gemma4Tables {
  /** `embed_tokens`, as stored. */
  embed: TableRow;
  /** `embed_tokens_per_layer`, scaled by √pleDim. */
  perLayer: TableRow;
}

/** One context to generate in, a token at a time. */
export interface Gemma4Generator {
  /** Starts the context over with `ids`, at least two, and room for `more`
   *  tokens after them. Gives the token that follows. */
  start(ids: readonly number[], more: number): Promise<number>;
  /** Adds `id` to the context and gives the token that follows. */
  next(id: number): Promise<number>;
  /** Drops the pooled buffers of every prompt length but the last one's.
   *  Call it after an answer. */
  trim(): void;
  /** Frees the context and the pool. The model stays its owner's. */
  dispose(): void;
}

/** A generator on `model`, with its own executor. */
export function createGemma4Generator(
  model: Gemma4Model,
  tables: Gemma4Tables,
  root: TgpuRoot,
): Gemma4Generator {
  const { cfg, dtype } = model;
  const ex = gpuExecutor(root);
  let context: Gemma4Context | undefined;

  const rows = (ids: readonly number[], row: TableRow, cols: number) => {
    const data = new Float32Array(ids.length * cols);
    ids.forEach((id, i) => data.set(row(id), i * cols));
    return tensor(root, data, { elems: data.length, dtype, dims: [ids.length, cols] });
  };
  const add = async (ids: readonly number[], held: Gemma4Context): Promise<number> => {
    const made: Value[] = [];
    try {
      const embed = rows(ids, tables.embed, cfg.hidden);
      made.push(embed);
      const ple = rows(ids, tables.perLayer, cfg.layers * cfg.pleDim);
      made.push(ple);
      const next = model.nextToken(model.forward({ embed, ple }, held));
      made.push(next);
      // The readback rides the forward's submit.
      return (await toArray(next, ex))[0]!;
    } finally {
      const [embed, ple, next] = made;
      if (next) ex.releaseValues([next]);
      embed?.buffer.destroy();
      ple?.buffer.destroy();
    }
  };

  return {
    start(ids, more) {
      // A context that has the room is kept: no forward reads a row past
      // its length.
      if (!context || context.positions < ids.length + more) {
        context?.dispose();
        context = undefined;
        context = model.createContext(root, ids.length + more);
      }
      context.length = 0;
      return add(ids, context);
    },
    next: (id) => add([id], context!),
    trim: () => ex.trim(),
    dispose() {
      context?.dispose();
      context = undefined;
      ex.dispose();
    },
  };
}
