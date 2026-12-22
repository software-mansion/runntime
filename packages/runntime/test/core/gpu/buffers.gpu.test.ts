/** tensor() over a buffer that is already on the GPU: the Value uses the
 *  caller's buffer itself, and a buffer that does not fit the shape throws.
 *  The shape and dtype arguments. And who frees the buffer of a disposed
 *  tensor(). */
import { d } from 'typegpu';
import { describe, expect, it, onTestFinished } from 'vitest';
import { tensor } from '../../../src/core/gpu/buffers.ts';
import { toArray } from '../../../src/core/gpu/eval.ts';
import { add, toChw, writeRows } from '../../../src/core/graph/ops.ts';
import {
  hwc4Meta,
  matrix,
  type GpuBufferRef,
  type Value,
  type ValueMeta,
} from '../../../src/core/graph/value.ts';
import { buffersSince, gpu, liveBuffers, requireFeature } from '../../gpu.ts';

const { root } = await gpu();

const { STORAGE, COPY_DST, COPY_SRC, UNIFORM } = GPUBufferUsage;

const f16Matrix = (rows: number, cols: number): ValueMeta => ({
  ...matrix(rows, cols),
  dtype: 'f16',
});

/** A raw buffer destroyed when the test ends. No COPY_SRC by default, which
 *  only a readback needs. */
function rawBuffer(size: number, usage = STORAGE | COPY_DST): GPUBuffer {
  const buffer = root.device.createBuffer({ size, usage });
  onTestFinished(() => buffer.destroy());
  return buffer;
}

function f32Buffer(count: number) {
  const buffer = root.createBuffer(d.arrayOf(d.f32, count)).$usage('storage');
  onTestFinished(() => buffer.destroy());
  return buffer;
}

function f16Buffer(count: number) {
  const buffer = root.createBuffer(d.arrayOf(d.f16, count)).$usage('storage');
  onTestFinished(() => buffer.destroy());
  return buffer;
}

const unwrapped = (buffer: GpuBufferRef | GPUBuffer): GPUBuffer =>
  'resourceType' in buffer ? root.unwrap(buffer) : buffer;

/** Fills the front of `buffer` with `values`, f16 ones padded to 4 bytes. */
function write(buffer: GPUBuffer, dtype: ValueMeta['dtype'], values: number[]): void {
  const data =
    dtype === 'f16'
      ? new Float16Array(values.length % 2 ? [...values, 0] : values)
      : new Float32Array(values);
  root.device.queue.writeBuffer(buffer, 0, data);
}

interface FitCase {
  name: string;
  make: () => GpuBufferRef | GPUBuffer;
  shape: readonly [number, number] | ValueMeta;
}

const FITS: FitCase[] = [
  { name: 'raw f32', make: () => rawBuffer(16), shape: [2, 2] },
  { name: 'TypeGPU f32', make: () => f32Buffer(4), shape: [2, 2] },
  { name: 'raw f16', make: () => rawBuffer(8), shape: f16Matrix(2, 2) },
  { name: 'TypeGPU f16', make: () => f16Buffer(4), shape: f16Matrix(2, 2) },
  { name: 'raw f16, odd count', make: () => rawBuffer(8), shape: f16Matrix(1, 3) },
  { name: 'TypeGPU f16, odd count', make: () => f16Buffer(4), shape: f16Matrix(1, 3) },
  { name: 'raw f32, larger', make: () => rawBuffer(20), shape: [2, 2] },
  { name: 'TypeGPU f32, larger', make: () => f32Buffer(7), shape: [2, 2] },
  { name: 'raw f16, larger', make: () => rawBuffer(12), shape: f16Matrix(2, 2) },
  { name: 'TypeGPU f16, larger', make: () => f16Buffer(6), shape: f16Matrix(1, 3) },
];

describe('tensor() over a GPU buffer', () => {
  it.for(FITS)('$name: reads the buffer itself, also after a refill', async (c, ctx) => {
    const { make, shape } = c;
    const meta = 'dtype' in shape ? shape : matrix(shape[0], shape[1]);
    if (meta.dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const buffer = make();
    const raw = unwrapped(buffer);
    write(raw, meta.dtype, [1, 2, 3, 4].slice(0, meta.elems));
    const before = liveBuffers();
    const x = tensor(root, buffer, shape);
    expect(buffersSince(before)).toEqual([]);
    expect(root.unwrap(x.buffer)).toBe(raw);

    expect([...(await toArray(add(x, 1)))]).toEqual([2, 3, 4, 5].slice(0, meta.elems));
    write(raw, meta.dtype, [-8, 0.5, 6, 0].slice(0, meta.elems));
    expect([...(await toArray(add(x, 1)))]).toEqual([-7, 1.5, 7, 1].slice(0, meta.elems));
  });

  it('takes an hwc4 shape', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    // One pixel per row, two rows, three channels padded to four.
    const buffer = rawBuffer(16);
    write(buffer, 'f16', [1, 2, 3, 0, 4, 5, 6, 0]);
    const x = tensor(root, buffer, hwc4Meta(3, 2, 1));
    expect([...(await toArray(toChw(x, 'f32')))]).toEqual([1, 4, 2, 5, 3, 6]);
  });

  it('takes the default root, and reads back a buffer with COPY_SRC', async () => {
    const buffer = rawBuffer(16, STORAGE | COPY_DST | COPY_SRC);
    write(buffer, 'f32', [1, 2, 3, 4]);
    expect([...(await toArray(tensor(buffer, [2, 2])))]).toEqual([1, 2, 3, 4]);
  });

  it.each<{ name: string; read: (x: Value) => Value; held: number[] }>([
    { name: 'the Value itself', read: (x) => x, held: [1, 2, 3, 4] },
    // Shares the buffer of x, and is copied in the submit that computes it.
    {
      name: 'a writeRows result',
      read: (x) => writeRows(x, tensor(root, new Float32Array([5, 6]), [1, 2]), 0),
      held: [5, 6, 3, 4],
    },
  ])('toArray() rejects a buffer without COPY_SRC: $name', async ({ read, held }) => {
    const buffer = rawBuffer(16);
    write(buffer, 'f32', [1, 2, 3, 4]);
    const x = tensor(root, buffer, [2, 2]);
    await expect(toArray(read(x))).rejects.toMatchObject({
      code: 'INVALID_ARGUMENT',
      message: expect.stringContaining('COPY_SRC'),
    });
    // Only the read fails: the ops before it ran, and the engine still works.
    expect([...(await toArray(add(x, 0)))]).toEqual(held);
  });

  it('accepts a buffer as large as a shader can bind', () => {
    const cap = root.device.limits.maxStorageBufferBindingSize;
    expect(tensor(root, rawBuffer(cap), [2, 2]).state).toBe('materialized');
  });

  it.each<{
    name: string;
    make: () => GpuBufferRef | GPUBuffer;
    shape: ValueMeta;
    code?: string;
    message: RegExp;
  }>([
    {
      name: 'a raw f32 buffer one element short',
      make: () => rawBuffer(12),
      shape: matrix(2, 2),
      message: /holds 12 bytes but the shape needs 16$/,
    },
    {
      name: 'a TypeGPU f32 buffer one element short',
      make: () => f32Buffer(3),
      shape: matrix(2, 2),
      message: /holds 12 bytes but the shape needs 16$/,
    },
    {
      name: 'a raw f16 buffer two elements short',
      make: () => rawBuffer(4),
      shape: f16Matrix(2, 2),
      message: /holds 4 bytes but the shape needs 8$/,
    },
    {
      name: 'a raw f16 buffer without the padding of an odd count',
      make: () => rawBuffer(6),
      shape: f16Matrix(1, 3),
      message: /holds 6 bytes but the shape needs 8 \(3 f16 elements and one of padding\)/,
    },
    {
      name: 'a TypeGPU f16 buffer without the padding of an odd count',
      make: () => f16Buffer(3),
      shape: f16Matrix(1, 3),
      message: /holds 6 bytes but the shape needs 8 \(3 f16 elements and one of padding\)/,
    },
    {
      name: 'an hwc4 buffer without the channel padding',
      make: () => rawBuffer(12),
      shape: hwc4Meta(3, 2, 1),
      message: /holds 12 bytes but the shape needs 16$/,
    },
    {
      name: 'a size that is not a multiple of 4',
      make: () => rawBuffer(10),
      shape: f16Matrix(2, 2),
      message: /holds 10 bytes, make its size a multiple of 4/,
    },
    {
      name: 'an f16 buffer under an f32 shape',
      make: () => f16Buffer(8),
      shape: matrix(2, 2),
      message: /holds arrayOf\(f16, 8\) but the shape is f32/,
    },
    {
      name: 'an f32 buffer under an f16 shape',
      make: () => f32Buffer(4),
      shape: f16Matrix(2, 2),
      message: /holds arrayOf\(f32, 4\) but the shape is f16/,
    },
    {
      name: 'a u32 buffer',
      make: () => root.createBuffer(d.arrayOf(d.u32, 4)).$usage('storage'),
      shape: matrix(2, 2),
      message: /holds arrayOf\(u32, 4\) but the shape is f32/,
    },
    {
      name: 'a raw buffer without STORAGE',
      make: () => rawBuffer(16, UNIFORM | COPY_DST | COPY_SRC),
      shape: matrix(2, 2),
      message: /needs STORAGE usage/,
    },
    {
      // $usage() cannot change a buffer that exists.
      name: 'a TypeGPU buffer over a raw one without STORAGE',
      make: () =>
        root.createBuffer(d.arrayOf(d.f32, 4), rawBuffer(16, UNIFORM | COPY_DST)).$usage('storage'),
      shape: matrix(2, 2),
      message: /needs STORAGE usage/,
    },
    {
      name: 'a quantW shape',
      make: () => rawBuffer(16),
      shape: { elems: 4, dtype: 'quantW', dims: [4, 4] },
      message: /cannot build a 'quantW' tensor/,
    },
    {
      name: 'a shape with no elements',
      make: () => rawBuffer(16),
      shape: matrix(0, 2),
      message: /the shape has no elements/,
    },
    {
      name: 'a buffer larger than a shader can bind',
      make: () => rawBuffer(root.device.limits.maxStorageBufferBindingSize + 4),
      shape: matrix(2, 2),
      code: 'UNSUPPORTED_DEVICE',
      message: /exceeds this device's maxStorageBufferBindingSize/,
    },
  ])('rejects $name', ({ make, shape, code = 'INVALID_ARGUMENT', message }) => {
    const buffer = make();
    expect(() => tensor(root, buffer, shape)).toThrow(
      expect.objectContaining({ code, message: expect.stringMatching(message) }),
    );
  });
});

describe('the shape of a tensor()', () => {
  it.for<{
    shape: readonly number[] | ValueMeta;
    dtype?: 'f32' | 'f16';
    expected: ValueMeta;
  }>([
    { shape: [6], expected: { elems: 6, dtype: 'f32', dims: [6] } },
    { shape: [2, 3], expected: { elems: 6, dtype: 'f32', dims: [2, 3] } },
    { shape: [1, 2, 3], expected: { elems: 6, dtype: 'f32', dims: [1, 2, 3] } },
    { shape: [1, 1, 2, 3], expected: { elems: 6, dtype: 'f32', dims: [1, 1, 2, 3] } },
    { shape: [2, 3], dtype: 'f32', expected: { elems: 6, dtype: 'f32', dims: [2, 3] } },
    { shape: [1, 2, 3], dtype: 'f16', expected: { elems: 6, dtype: 'f16', dims: [1, 2, 3] } },
    { shape: matrix(2, 3), dtype: 'f16', expected: { elems: 6, dtype: 'f16', dims: [2, 3] } },
    { shape: f16Matrix(2, 3), expected: { elems: 6, dtype: 'f16', dims: [2, 3] } },
    { shape: f16Matrix(2, 3), dtype: 'f32', expected: { elems: 6, dtype: 'f32', dims: [2, 3] } },
  ])('$shape as $dtype, from an array and a buffer', async ({ shape, dtype, expected }, ctx) => {
    if (expected.dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const numbers = [1, 2, 3, 4, 5, 6];
    const buffer = rawBuffer(expected.dtype === 'f16' ? 12 : 24);
    write(buffer, expected.dtype, numbers);
    // With and without the root argument.
    const uploaded = tensor(new Float32Array(numbers), shape, dtype);
    onTestFinished(() => uploaded.dispose());
    for (const x of [uploaded, tensor(root, buffer, shape, dtype)]) {
      expect(x.shape).toEqual(expected);
      expect([...(await toArray(add(x, 1)))]).toEqual([2, 3, 4, 5, 6, 7]);
    }
  });

  it('does not follow later changes to the shape array', () => {
    const shape = [2, 2];
    const x = tensor(root, rawBuffer(16), shape);
    shape[0] = 4;
    expect(x.shape.dims).toEqual([2, 2]);
  });

  // Each multiplies to the 4 elements of the data, except [] and NaN.
  it.each([[[-2, -2]], [[2.5, 1.6]], [[NaN, 2]], [[]]])('rejects [%s]', (shape) => {
    for (const data of [new Float32Array(4), rawBuffer(16)]) {
      expect(() => tensor(root, data, shape)).toThrow(
        expect.objectContaining({
          code: 'INVALID_ARGUMENT',
          message: expect.stringMatching(/has to be a list of whole numbers/),
        }),
      );
    }
  });
});

describe('dispose() of a tensor()', () => {
  it.for([matrix(2, 2), f16Matrix(2, 2)])('destroys an uploaded $dtype buffer', (shape, ctx) => {
    if (shape.dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const before = liveBuffers();
    const x = tensor(root, new Float32Array(4), shape);
    expect(buffersSince(before)).toHaveLength(1);
    x.dispose();
    expect(buffersSince(before)).toEqual([]);
  });

  it.for(FITS)('leaves the caller’s $name buffer alive, out of the pool', async (c, ctx) => {
    const { make, shape } = c;
    const meta = 'dtype' in shape ? shape : matrix(shape[0], shape[1]);
    if (meta.dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const buffer = make();
    const raw = unwrapped(buffer);
    write(raw, meta.dtype, [1, 2, 3, 4].slice(0, meta.elems));
    const x = tensor(root, buffer, shape);
    const y = add(x, 1);
    await toArray(y);
    x.dispose();
    expect(liveBuffers().has(raw)).toBe(true);

    // The same size and dtype: the pool would hand the buffer out here.
    const again = tensor(root, buffer, shape);
    const z = add(again, 2);
    expect([...(await toArray(z))]).toEqual([3, 4, 5, 6].slice(0, meta.elems));
    expect(root.unwrap(z.buffer)).not.toBe(raw);
    y.dispose();
    z.dispose();
  });
});
