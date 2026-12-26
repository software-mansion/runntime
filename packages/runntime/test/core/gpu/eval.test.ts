/** gpuExecutor transient buffer lifetimes: per-submit uploads registered
 *  through ctx.transient() are destroyed once their submit runs, stay alive
 *  across captureFrame replays until dispose(), and are freed on dropQueued(). */
import type { TgpuRoot } from 'typegpu';
import { describe, expect, it } from 'vitest';
import { evalValues, gpuExecutor } from '../../../src/core/gpu/eval.ts';
import { gatherRows } from '../../../src/core/graph/ops.ts';
import { materialized, matrix, type GpuBufferRef } from '../../../src/core/graph/value.ts';

interface StubBuffer {
  dataType: unknown;
  destroyed: boolean;
  $usage(): StubBuffer;
  destroy(): void;
}

function stubRoot() {
  const buffers: StubBuffer[] = [];
  const live = new Set<StubBuffer>();
  let submits = 0;

  const root = {
    device: {
      features: new Set<string>(),
      limits: { maxStorageBufferBindingSize: 1 << 24 },
      queue: {
        writeBuffer: () => undefined,
        submit: () => {
          submits++;
        },
      },
      createCommandEncoder: () => ({
        beginComputePass: () => ({
          setPipeline: () => undefined,
          setBindGroup: () => undefined,
          dispatchWorkgroups: () => undefined,
          end: () => undefined,
        }),
        finish: () => ({}),
      }),
    },
    createBuffer: (dataType: unknown) => {
      const buf: StubBuffer = {
        dataType,
        destroyed: false,
        $usage() {
          return this;
        },
        destroy() {
          if (this.destroyed) return;
          this.destroyed = true;
          live.delete(this);
        },
      };
      buffers.push(buf);
      live.add(buf);
      return buf;
    },
    createUniform: () => ({ write: () => undefined }),
    createComputePipeline: () => ({
      $name() {
        return this;
      },
      with() {
        return this;
      },
      dispatchWorkgroups: () => undefined,
    }),
    createBindGroup: (layout: object, entries: object) => ({ layout, entries }),
    unwrap: (x: unknown) => x,
  } as unknown as TgpuRoot;

  return {
    root,
    buffers,
    live,
    get submits() {
      return submits;
    },
  };
}

function fakeF32Input(root: TgpuRoot, rows: number, cols: number) {
  const buf = (root as unknown as { createBuffer(t: unknown): StubBuffer }).createBuffer({
    elementType: { type: 'f32' },
  });
  return materialized(matrix(rows, cols), buf as unknown as GpuBufferRef);
}

describe('gpuExecutor transient buffers', () => {
  it('destroys gatherRows index uploads after each submit', () => {
    const stub = stubRoot();
    const ex = gpuExecutor(stub.root);
    const x = fakeF32Input(stub.root, 4, 8);

    const out1 = gatherRows(x, [3, 0, 3]);
    evalValues([out1], ex);
    const afterFirst = stub.live.size;
    const u32Buffers = () =>
      stub.buffers.filter(
        (b) => (b.dataType as { elementType?: { type?: string } })?.elementType?.type === 'u32',
      );
    expect(u32Buffers()).toHaveLength(1);
    expect(u32Buffers()[0]!.destroyed).toBe(true);

    ex.releaseValues([out1]);
    const out2 = gatherRows(x, [1, 2, 0]);
    evalValues([out2], ex);
    expect(stub.live.size).toBe(afterFirst);
    expect(u32Buffers()).toHaveLength(2);
    expect(u32Buffers()[1]!.destroyed).toBe(true);

    ex.releaseValues([out2]);
    ex.dispose();
  });

  it('keeps transient buffers alive across captureFrame replays and frees them on dispose', () => {
    const stub = stubRoot();
    const ex = gpuExecutor(stub.root);
    const x = fakeF32Input(stub.root, 4, 8);

    const frame = ex.captureFrame(() => {
      const out = gatherRows(x, [3, 0, 3]);
      evalValues([out], ex);
      return out;
    });

    // The index upload must stay alive while the captured frame can be replayed.
    const u32Buffers = stub.buffers.filter(
      (b) => (b.dataType as { elementType?: { type?: string } })?.elementType?.type === 'u32',
    );
    expect(u32Buffers).toHaveLength(1);
    expect(u32Buffers[0]!.destroyed).toBe(false);

    frame.replay();
    expect(u32Buffers[0]!.destroyed).toBe(false);

    ex.dispose();
    expect(u32Buffers[0]!.destroyed).toBe(true);
  });

  it('destroys queued transient buffers on dropQueued', () => {
    const stub = stubRoot();
    const ex = gpuExecutor(stub.root);
    const x = fakeF32Input(stub.root, 4, 8);
    const out = gatherRows(x, [2, 1]);
    const outBuf = ex.acquireOutput(out.shape);

    ex.dispatch(out, [x.buffer], outBuf, undefined);
    const u32Buffers = stub.buffers.filter(
      (b) => (b.dataType as { elementType?: { type?: string } })?.elementType?.type === 'u32',
    );
    expect(u32Buffers).toHaveLength(1);
    expect(u32Buffers[0]!.destroyed).toBe(false);

    ex.dropQueued!();
    expect(u32Buffers[0]!.destroyed).toBe(true);

    ex.releaseOutput(outBuf, out.shape);
    ex.dispose();
  });
});
