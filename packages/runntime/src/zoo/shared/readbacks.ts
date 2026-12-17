/** Readback buffers for a runner whose calls overlap: every call in flight
 *  reads back through a buffer of its own, so a call can submit before the
 *  one before it has read. */

/** Readback buffers kept for the calls to come. A call in flight beyond
 *  them makes a buffer of its own and destroys it when it is done, so a
 *  burst of calls leaves no more than this many behind. */
export const IDLE_READBACKS = 4;

/** Buffers of `size` bytes to copy results into and map. */
export function createReadbacks(device: GPUDevice, size: number) {
  const readbacks = new Set<GPUBuffer>();
  const idle: GPUBuffer[] = [];
  let disposed = false;
  return {
    /** A buffer no other call holds, unmapped. */
    take(): GPUBuffer {
      const kept = idle.pop();
      if (kept) return kept;
      const made = device.createBuffer({
        size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      readbacks.add(made);
      return made;
    },
    /** Takes back a buffer of take() once its call is done, mapped or not.
     *  It is kept for a call to come, or destroyed when IDLE_READBACKS are
     *  kept already. */
    release(readback: GPUBuffer): void {
      // dispose() has destroyed the buffer of a call it found in flight.
      if (disposed) return;
      if (idle.length < IDLE_READBACKS) {
        if (readback.mapState === 'mapped') readback.unmap();
        idle.push(readback);
      } else {
        readbacks.delete(readback);
        readback.destroy();
      }
    },
    /** Destroys every buffer. A call in flight rejects: destroy() ends its
     *  pending map. */
    dispose(): void {
      disposed = true;
      for (const readback of readbacks) readback.destroy();
    },
  };
}
