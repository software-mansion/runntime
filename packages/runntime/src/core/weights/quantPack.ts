/** Packs int weights into the quantW layout that kernels/quantCommon.ts
 *  documents. */

/** Packs `packed`, a row-major output-first [n, k] matrix of signed int`bits`
 *  values as QuantTensor.packed() gives them (torch's Linear layout, in the
 *  checkpoint's bytes), into quantW words for one expert's logical [k, n]
 *  weight: 16-value tiles per (4-column unit, 4-row chunk), column-major in
 *  the tile at `bits` per value, lowest bits first, tiles k4-major per unit.
 *  k and n must be multiples of 4.
 *
 *  A tile column is 4 values in a row of `packed`, so its bytes go into the
 *  words as they are: 4 to a word for int8, 2 for int4.
 *
 *  The f32 scales [k / groupSize, n] need no packing: the kernels read them
 *  row-major as they are, so the group size does not change the words. */
export function packQuantW(packed: Uint8Array, k: number, n: number, bits: 4 | 8): Uint32Array {
  const words = new Uint32Array((k * n * bits) / 32);
  const rowBytes = (k * bits) / 8;
  let w = 0;
  for (let unit = 0; unit < n / 4; unit++) {
    // the unit's 4 columns, each a row of `packed`
    const c0 = unit * 4 * rowBytes;
    const c1 = c0 + rowBytes;
    const c2 = c1 + rowBytes;
    const c3 = c2 + rowBytes;
    if (bits === 4) {
      for (let i = 0; i < rowBytes; i += 2) {
        words[w++] =
          packed[c0 + i]! |
          (packed[c0 + i + 1]! << 8) |
          (packed[c1 + i]! << 16) |
          (packed[c1 + i + 1]! << 24);
        words[w++] =
          packed[c2 + i]! |
          (packed[c2 + i + 1]! << 8) |
          (packed[c3 + i]! << 16) |
          (packed[c3 + i + 1]! << 24);
      }
      continue;
    }
    for (let i = 0; i < rowBytes; i += 4) {
      for (let c = c0 + i; c <= c3 + i; c += rowBytes) {
        words[w++] =
          packed[c]! | (packed[c + 1]! << 8) | (packed[c + 2]! << 16) | (packed[c + 3]! << 24);
      }
    }
  }
  return words;
}
