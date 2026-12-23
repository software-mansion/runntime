/** The layer layout of Gemma 4 E2B, against its config.json. */
import { describe, expect, it } from 'vitest';
import { firstSharedLayer, GEMMA4_E2B, kvSource } from '../../../src/zoo/gemma4/config.ts';

describe('GEMMA4_E2B', () => {
  it('has a full layer after every four sliding ones', () => {
    const full = GEMMA4_E2B.layerTypes.flatMap((type, i) => (type === 'full' ? [i] : []));
    expect(full).toEqual([4, 9, 14, 19, 24, 29, 34]);
  });

  // 35 layers, the last 20 shared: layers 15 to 34 read the keys and values
  // of layer 13, the last sliding one before them, or 14, the last full one.
  it('shares the keys and values of layers 13 and 14 from layer 15 on', () => {
    expect(firstSharedLayer(GEMMA4_E2B)).toBe(15);
    expect(kvSource(GEMMA4_E2B, 'sliding')).toBe(13);
    expect(kvSource(GEMMA4_E2B, 'full')).toBe(14);
  });
});
