/** Zero checkpoints with the tensor names of the hosted Moonshine and
 *  Moonshine Streaming files, for the model load tests. */
import type { AnyModule } from '../../../src/core/nn/module.ts';
import { zeroCheckpoint } from '../chunkedLoad.ts';

/** A zero checkpoint that `model`, a Moonshine or Moonshine Streaming model
 *  of width `hidden`, loads, with the tied `proj_out.weight` of `vocab` rows
 *  and `extra` on top under checkpoint names. */
export function moonshineFile(
  model: AnyModule,
  { hidden, vocab }: { hidden: number; vocab: number },
  extra: Record<string, number[]> = {},
): Uint8Array {
  return zeroCheckpoint(model, [], {
    'proj_out.weight': [vocab, hidden],
    ...extra,
  });
}
