/** Readback fused into a submit: the staging copy for a set of Values
 *  rides the same command buffer as the compute pass that produces them.
 *  One request may be pending at a time; the next submit consumes it. */

import type { TgpuRoot } from 'typegpu';
import type { Value } from '../graph/value.ts';
import { leaseStaging, readableBuffer, shapeSpan } from './buffers.ts';

export interface PendingReadback {
  values: readonly Value[];
  resolve: (a: Float32Array[]) => void;
  reject: (e: unknown) => void;
}

export class ReadbackQueue {
  private pending: PendingReadback | undefined;

  constructor(private readonly root: TgpuRoot) {}

  request(values: readonly Value[]): Promise<Float32Array[]> {
    if (this.pending !== undefined) {
      throw new Error('readbackManyOnSubmit: a readback is already queued for the next submit');
    }
    return new Promise<Float32Array[]>((resolve, reject) => {
      this.pending = { values, resolve, reject };
    });
  }

  isPendingFor(value: Value): boolean {
    return this.pending?.values[0] === value;
  }

  rejectPending(err: unknown): void {
    if (this.pending === undefined) return;
    const rb = this.pending;
    this.pending = undefined;
    rb.reject(err);
  }

  /** Removes the queued request and returns it, for a submit that runs
   *  later: it then carries this request, not one queued in between. */
  take(): PendingReadback | undefined {
    const rb = this.pending;
    this.pending = undefined;
    return rb;
  }

  submit(build: (encoder: GPUCommandEncoder) => void, rb = this.take()): void {
    const encoder = this.root.device.createCommandEncoder();
    let finish: ((err?: unknown) => void) | undefined;
    try {
      build(encoder);
      if (rb !== undefined) finish = this.encodeReadback(encoder, rb);
      this.root.device.queue.submit([encoder.finish()]);
    } catch (err) {
      if (finish !== undefined) finish(err);
      else rb?.reject(err);
      throw err;
    }
    finish?.();
  }

  private encodeReadback(
    encoder: GPUCommandEncoder,
    rb: PendingReadback,
  ): ((err?: unknown) => void) | undefined {
    let lease: ReturnType<typeof leaseStaging>;
    const spans: (ReturnType<typeof shapeSpan> & { buffer: GPUBuffer })[] = [];
    let total = 0;
    try {
      for (const v of rb.values) {
        const span = { buffer: readableBuffer(this.root, v.buffer), ...shapeSpan(v.shape) };
        spans.push(span);
        total += span.bytes;
      }
      lease = leaseStaging(this.root, total);
      let offset = 0;
      for (const { buffer, bytes } of spans) {
        encoder.copyBufferToBuffer(buffer, 0, lease.staging, offset, bytes);
        offset += bytes;
      }
    } catch (err) {
      rb.reject(err);
      return undefined;
    }
    return (err?: unknown) => {
      if (err !== undefined) {
        rb.reject(err);
        void lease.finish(() => undefined).catch(() => undefined);
        return;
      }
      lease
        .finish((mapped) => {
          const outs: Float32Array[] = [];
          let offset = 0;
          for (const span of spans) {
            outs.push(span.decode(mapped, offset));
            offset += span.bytes;
          }
          return outs;
        })
        .then(rb.resolve, rb.reject);
    };
  }
}
