import { describe, expect, it } from 'vitest';
import { VersorMT } from '../../../src/zoo/versormt/model.ts';
import { materializedInput } from '../../core/graph/values.ts';
import { standInWeights } from '../attentionScales.ts';
import { TINY_CONFIG } from './tinyConfig.ts';

const { vocabSize: v, embeddingDim: e } = TINY_CONFIG;

describe('VersorMT output table', () => {
  // The reference scores the rows emptyRows with head_extra, in its order.
  it('writes head_extra over the rows emptyRows, then transposes', () => {
    const model = standInWeights(new VersorMT(TINY_CONFIG));
    const rows = materializedInput([v, e]);
    const table = materializedInput([e, v]);
    const [extraWrites, tableWrites] = model.outTableWrites(rows, table);

    const written = extraWrites!.map((write) => {
      const [dst, src] = write.pending!.inputs;
      expect(dst).toBe(rows);
      expect(src!.pending!.op).toBe('sliceRows');
      expect(src!.pending!.inputs[0]).toBe(model.head_extra.value);
      expect(src!.shape.dims).toEqual([1, e]);
      // The first attr of both ops is the row they start at.
      return { row: write.pending!.attrs![0], extraRow: src!.pending!.attrs![0] };
    });
    expect(written).toEqual([
      { row: 5, extraRow: 0 },
      { row: 2, extraRow: 1 },
    ]);

    expect(tableWrites).toHaveLength(1);
    const [dst, src] = tableWrites![0]!.pending!.inputs;
    expect(dst).toBe(table);
    expect(src!.pending!.op).toBe('transpose');
    expect(src!.pending!.inputs[0]).toBe(rows);
  });
});
