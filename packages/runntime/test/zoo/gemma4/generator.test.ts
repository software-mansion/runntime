/** tableRows on tables written by hand, one per format it reads. */
import { describe, expect, it } from 'vitest';
import { f32ArrayToF16Bits } from '../../../src/core/weights/convert.ts';
import type { FileTensor, QuantTensor } from '../../../src/core/weights/safetensors.ts';
import { tableRows } from '../../../src/zoo/gemma4/generator.ts';

const unread = () => Promise.reject(new Error('not read'));

/** A [rows, 4] float table in the file. */
function fileTable(
  dtype: FileTensor['dtype'],
  read: Partial<Pick<FileTensor, 'f32' | 'u16'>>,
  rows: number,
): FileTensor {
  return {
    kind: 'file',
    dtype,
    shape: [rows, 4],
    byteLength: 0,
    sources: [],
    f32: unread,
    u16: unread,
    halfWords: unread,
    words: unread,
    ...read,
  };
}

/** A [rows, 4] quantized table with groups of 2. */
function quantTable(
  bits: 4 | 8,
  packed: number[],
  scales: Uint16Array | Float32Array,
  rows: number,
): QuantTensor {
  return {
    kind: 'quant',
    name: 'table',
    bits,
    groupSize: 2,
    shape: [rows, 4],
    byteLength: 0,
    sources: [],
    f32: unread,
    u16: unread,
    halfWords: unread,
    words: unread,
    ints: unread,
    packed: () => Promise.resolve(Uint8Array.from(packed)),
    scales: () => Promise.resolve(scales),
  };
}

const FLOATS = Float32Array.of(1, -2, 0.5, 4, -8, 16, 0.25, -1);
const f32Table = () => fileTable('F32', { f32: () => Promise.resolve(FLOATS) }, 2);
const f16 = (values: number[]) => f32ArrayToF16Bits(Float32Array.from(values)).data;
// Row 1 is the ints [-8, 7, 1, -1]: two a byte, the first in the low nibble,
// so 0x78 and 0xF1.
const INT4 = [0x21, 0x43, 0x78, 0xf1];

describe('tableRows', () => {
  it('reads the rows of an F32 table', async () => {
    const row = await tableRows(f32Table());
    expect(Array.from(row(0))).toEqual([1, -2, 0.5, 4]);
    expect(Array.from(row(1))).toEqual([-8, 16, 0.25, -1]);
  });

  it('multiplies a row by the scale', async () => {
    const row = await tableRows(f32Table(), 2);
    expect(Array.from(row(1))).toEqual([-16, 32, 0.5, -2]);
  });

  // The groups of row 1 scale by 0.5 and 2.
  it.each([
    ['f16 scales, as a file stores them', f16([1, 1, 0.5, 2])],
    ['f32 scales', Float32Array.of(1, 1, 0.5, 2)],
  ])('reads the rows of an int4 table with %s', async (_, scales) => {
    const row = await tableRows(quantTable(4, INT4, scales, 2));
    expect(Array.from(row(0))).toEqual([1, 2, 3, 4]);
    expect(Array.from(row(1))).toEqual([-4, 3.5, 2, -2]);
  });

  it.each([
    ['int8', quantTable(8, [1, 2, 3, 4, 5, 6, 7, 8], f16([1, 1, 1, 1]), 2)],
    ['F16', fileTable('F16', {}, 2)],
    ['BF16', fileTable('BF16', {}, 2)],
  ])('throws CHECKPOINT_MISMATCH for an %s table', async (_, table) => {
    await expect(tableRows(table)).rejects.toMatchObject({ code: 'CHECKPOINT_MISMATCH' });
  });
});
