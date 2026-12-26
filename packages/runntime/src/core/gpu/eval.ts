/** The WebGPU Executor for the eager eval driver: every node's dispatch is
 *  batched into one compute pass and submitted once. Per-op kernel selection
 *  lives in gpu/dispatch. */

import { d } from 'typegpu';
import type { TgpuRoot } from 'typegpu';
import {
  type F16Buffer,
  type F32Buffer,
  type FloatBuffer,
  type KernelHandle,
  SUBGROUP_WIDTH,
} from '../kernels/common.ts';
import { checkBindable, createStorageFor, readbackShape, readbackShapes } from './buffers.ts';
import { BufferPool } from './bufferPool.ts';
import { elemFor } from '../kernels/elem.ts';
import {
  type DispatchExtras,
  evalValues as evalValuesWith,
  toArray as toArrayWith,
  type Executor,
  type Readback,
  type Releaser,
} from '../graph/evalCore.ts';
import type { GpuPerfSink, GpuSubmitTiming } from './perf.ts';
import { encodePass } from './encode.ts';
import { encodeTimed, type KernelTiming, profileHandles } from './timing.ts';
import { type PendingReadback, ReadbackQueue } from './readbackQueue.ts';
import { compilePipelines, needsAsyncCompile } from './asyncCompile.ts';
import type { GpuBufferRef, Value } from '../graph/value.ts';
import { defaultRoot, executorPerRoot, setDefaultRoot } from './context.ts';
import { copyChHwc4Handle } from '../kernels/conv/hwc4.ts';
import { sliceRowsHandle } from '../kernels/shape/rows.ts';
import { specFor } from './dispatch/registry.ts';
import { concatChannelsHwc4Spec } from './dispatch/conv.ts';
import { reshapeSpec } from './dispatch/shape.ts';
import {
  type DispatchCtx,
  type FloatDtype,
  narrow,
  narrowFloat,
  pipelineFor,
} from './dispatch/spec.ts';

export type { Executor, Readback, Releaser };

/** Evaluates pending Values now, on the initRunntime() executor or on `ex`. */
export function evalValues(targets: readonly Value[], ex?: Executor): void {
  evalValuesWith(targets, ex ?? defaultExecutor());
}

/** Readback fused into the next submit, so a step costs one submit and one map
 *  round-trip rather than two submits. */
export interface FusedReadback {
  /** Resolves after the next submit() or replay(); one request at a time. */
  readbackOnSubmit(value: Value): Promise<Float32Array>;
  /** Several values through one staging copy, resolved together. */
  readbackManyOnSubmit(values: readonly Value[]): Promise<Float32Array[]>;
  /** toArray with the copy fused into the eval's own submit. */
  toArrayFused(value: Value): Promise<Float32Array>;
}

/** Frees pooled buffers a model has stopped using. */
export interface TrimExecutor {
  /** Destroys the free pooled buffers of every size no eval has used since
   *  the last trim. A model whose input length varies calls it after each
   *  call, or its pool keeps a set of buffers for every length it has seen.
   *  Does nothing once captured: the replay owns the pool's buffers. */
  trim(): void;
}

/** The executor gpuExecutor() and initRunntime() return: it evaluates and
 *  reads back Values, frees their buffers, and can capture a frame to replay
 *  it. */
export type RunntimeExecutor = Executor &
  Readback &
  Releaser &
  CaptureExecutor &
  FusedReadback &
  TrimExecutor;

/** Sets the device every model runs on and returns its executor. Call it
 *  once at startup, before the first create<Task>(). */
export function initRunntime(root: TgpuRoot): RunntimeExecutor {
  setDefaultRoot(root);
  let ex = executorPerRoot.get(root) as RunntimeExecutor | undefined;
  if (!ex) {
    ex = gpuExecutor(root);
    executorPerRoot.set(root, ex);
  }
  return ex;
}

export function defaultExecutor(): RunntimeExecutor {
  return initRunntime(defaultRoot());
}

/** Read a Value's numbers on the CPU, evaluating it first if still pending. */
export async function toArray(value: Value, ex?: Executor & Readback): Promise<Float32Array> {
  const executor = ex ?? defaultExecutor();
  return 'toArrayFused' in executor
    ? (executor as RunntimeExecutor).toArrayFused(value)
    : toArrayWith(value, executor);
}

export type { KernelTiming };

/** Capture and replay: records one frame's dispatches, then re-submits them
 *  without walking the graph again. Fixed-shape forwards only. */
export interface CaptureExecutor {
  /** Runs `fn` once, recording every dispatch. The executor is replay-only
   *  afterwards, until dispose(), which also ends the replays. Keep `targets` — their buffers stay valid across replays — and
   *  overwrite inputs in place before each replay. */
  captureFrame<T>(fn: () => T): {
    targets: T;
    /** Resolves once the recording's own submit has run. That submit waits
     *  while a pipeline of the frame compiles without blocking, in this
     *  model's warm-up or another's on the same device, and encodeReplay()
     *  and profileReplay() throw until it has run.
     *  Rejects with RunntimeError `EXECUTION_FAILED` when a pipeline does
     *  not compile. */
    ready: Promise<void>;
    replay: () => void;
    /** Records the frame's dispatches into `encoder` without submitting, so
     *  other work can run before and after it in one command buffer. */
    encodeReplay: (encoder: GPUCommandEncoder) => void;
    /** Replays once with a timestamp pair per dispatch. Per-dispatch passes
     *  remove overlap, so read the sum as relative attribution only. */
    profileReplay: () => Promise<KernelTiming[] | undefined>;
  };
}

/** Whether the subgroup kernel routes (smallm matmul, the subgroup attention
 *  routes) can run on `device`. The feature alone is not enough: a 16-wide
 *  subgroup folds half the sums. */
export function subgroupKernelsOk(device: GPUDevice): boolean {
  return (
    device.features.has('subgroups') &&
    ((device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number } }).adapterInfo
      ?.subgroupMinSize ?? 0) >= SUBGROUP_WIDTH
  );
}

/** Builds the executor for one device. Create it once and reuse it; pooled
 *  buffers and memoized bind groups only pay off across calls. */
export function gpuExecutor(root: TgpuRoot, opts: { perf?: GpuPerfSink } = {}): RunntimeExecutor {
  const perf = opts.perf;
  const canTime = root.device.features.has('timestamp-query');
  const subgroupsOk = subgroupKernelsOk(root.device);
  const pool = new BufferPool((shape) => createStorageFor(root, shape));
  const handles: KernelHandle[] = [];
  // Stable small ints so buffers and pipelines can key the handle memo.
  const objectIds = new WeakMap<object, number>();
  let nextObjectId = 1;
  const idOf = (o: object): number => {
    let id = objectIds.get(o);
    if (id === undefined) {
      id = nextObjectId++;
      objectIds.set(o, id);
    }
    return id;
  };
  /** Memo key to the handles a dispatch encoded. */
  const handleCache = new Map<string, KernelHandle[]>();
  /** Dummies and scratches, destroyed with the executor. A replaced scratch
   *  stays here: memoized handles may still bind it. */
  const owned: { destroy(): void }[] = [];
  /** Per-submit uploads registered through ctx.transient(). */
  const transients: { destroy(): void }[] = [];

  // Filler for bind slots a pipeline never reads. One per dtype, 4 elements,
  // since vec4 layouts need 16 bytes minimum.
  let dummyF32: F32Buffer | undefined;
  let dummyF16: F16Buffer | undefined;
  function dummy(dtype: 'f32'): F32Buffer;
  function dummy(dtype: 'f16'): F16Buffer;
  function dummy(dtype: FloatDtype): FloatBuffer;
  function dummy(dtype: FloatDtype): FloatBuffer {
    if (dtype === 'f16') {
      if (dummyF16 === undefined) {
        dummyF16 = root.createBuffer(d.arrayOf(d.f16, 4)).$usage('storage');
        owned.push(dummyF16);
      }
      return dummyF16;
    }
    if (dummyF32 === undefined) {
      dummyF32 = root.createBuffer(d.arrayOf(d.f32, 4)).$usage('storage');
      owned.push(dummyF32);
    }
    return dummyF32;
  }

  // Replay-only once captured: a fresh eval would acquire pooled buffers
  // aliasing the captured frame's intermediates.
  let capturing: KernelHandle[] | undefined;
  let frozen = false;
  /** Bumped by dispose(), so a replay recorded before it throws instead of
   *  binding destroyed buffers. */
  let disposals = 0;

  const readbacks = new ReadbackQueue(root);
  /** The last submit waiting for its pipelines to compile. Later submits and
   *  readbacks wait for it, so GPU work keeps the order it was issued in. */
  let deferred: Promise<void> | undefined;
  const mustDefer = (batch: readonly KernelHandle[]): boolean =>
    deferred !== undefined || needsAsyncCompile(root.device, batch);
  /** Runs `submit` once `batch`'s pipelines are compiled and every earlier
   *  deferred submit has run. A failure rejects the readback queued for it. */
  const submitWhenCompiled = (
    batch: readonly KernelHandle[],
    submit: (rb: PendingReadback | undefined) => void,
    onAbort?: readonly { destroy(): void }[],
  ): void => {
    const rb = readbacks.take();
    const earlier = deferred;
    const run = async (): Promise<void> => {
      let submitted = false;
      try {
        await Promise.all([earlier, compilePipelines(batch.map((h) => h.pipeline))]);
        submitted = true;
        submit(rb);
      } catch (err) {
        if (!submitted && onAbort !== undefined) {
          for (const b of onAbort) b.destroy();
        }
        rb?.reject(err);
        throw err;
      }
    };
    const tail = run();
    deferred = tail;
    const settle = () => {
      if (deferred === tail) deferred = undefined;
    };
    tail.then(settle, settle);
  };
  const submitBatch = (
    batch: readonly KernelHandle[],
    rb?: PendingReadback,
    batchTransients?: readonly { destroy(): void }[],
  ): void => {
    let readTiming: (() => Promise<GpuSubmitTiming>) | undefined;
    try {
      readbacks.submit((encoder) => {
        if (perf !== undefined && canTime) {
          readTiming = encodeTimed(root.device, encoder, batch, perf.perOp === true);
        } else {
          encodePass(encoder, batch);
        }
      }, rb);
    } finally {
      if (batchTransients !== undefined) {
        for (const b of batchTransients) b.destroy();
      }
    }
    perf?.onSubmit(batch.length, readTiming?.());
  };
  const scratches = new Map<string, { buf: F32Buffer; elems: number }>();
  const ctx: DispatchCtx = {
    root,
    subgroupsOk,
    dummy,
    scratch: (key, elems) => {
      let s = scratches.get(key);
      if (s === undefined || s.elems < elems) {
        checkBindable(root, 4 * elems, `${key} scratch`);
        s = { buf: root.createBuffer(d.arrayOf(d.f32, elems)).$usage('storage'), elems };
        scratches.set(key, s);
        owned.push(s.buf);
      }
      return s.buf;
    },
    transient: (buffer) => {
      transients.push(buffer);
    },
  };
  /** Everything a dispatch's uniforms and bind group derive from. A decode
   *  loop re-issues the same dispatches against pool-cycled buffers, so a hit
   *  skips every per-step allocation. */
  const memoKey = (
    node: Value,
    pipeline: object,
    inputs: readonly GpuBufferRef[],
    out: GpuBufferRef,
    extras: DispatchExtras | undefined,
  ): string => {
    const p = node.pending!;
    const parts: (string | number)[] = [p.op, idOf(pipeline), idOf(out)];
    for (const b of inputs) parts.push(idOf(b));
    for (const input of p.inputs) parts.push(-1, ...(input.shape.dims ?? [input.shape.elems]));
    parts.push(-2, ...(node.shape.dims ?? [node.shape.elems]));
    if (p.attrs) parts.push(-3, ...p.attrs);
    if (p.scalar !== undefined) parts.push(-4, p.scalar);
    if (extras !== undefined) {
      parts.push(
        -5,
        extras.outBase ?? 0,
        extras.outElems ?? 0,
        extras.addend !== undefined ? idOf(extras.addend) : -1,
      );
    }
    return parts.join(':');
  };

  const executor: RunntimeExecutor = {
    captureFrame: <T>(fn: () => T) => {
      if (frozen || capturing) throw new Error('captureFrame: executor already captured');
      capturing = [];
      const targets = fn();
      const recorded = capturing;
      capturing = undefined;
      frozen = true;
      if (recorded.length === 0) throw new Error('captureFrame: fn() submitted no GPU work');
      const recordedAt = disposals;
      const live = () => {
        if (disposals !== recordedAt) throw new Error('captureFrame: replay after dispose()');
      };
      return {
        targets,
        ready: deferred ?? Promise.resolve(),
        replay: () => {
          live();
          const submit = (rb?: PendingReadback) =>
            readbacks.submit((encoder) => encodePass(encoder, recorded), rb);
          if (mustDefer(recorded)) submitWhenCompiled(recorded, submit);
          else submit();
        },
        encodeReplay: (encoder) => {
          live();
          encodePass(encoder, recorded);
        },
        profileReplay: () => {
          live();
          return profileHandles(root.device, recorded);
        },
      };
    },
    acquireOutput: (shape) => {
      if (frozen) {
        throw new Error(
          'gpuExecutor: executor is replay-only after captureFrame() — use replay(), or a separate executor for other work',
        );
      }
      return pool.acquire(shape);
    },
    releaseOutput: (buffer, shape) => pool.release(buffer, shape),
    // Forgets every handle, dummy and scratch it destroys, so a later
    // dispatch makes fresh ones instead of binding a destroyed buffer. A
    // captured executor can eval and capture again; its old replays throw.
    dispose: () => {
      frozen = false;
      disposals++;
      pool.dispose();
      for (const b of owned.splice(0)) b.destroy();
      for (const b of transients.splice(0)) b.destroy();
      handleCache.clear();
      scratches.clear();
      dummyF32 = undefined;
      dummyF16 = undefined;
    },
    trim: () => {
      // Memoized handles bind the destroyed buffers.
      if (!frozen && pool.trim()) handleCache.clear();
    },
    /** Queues one node's kernel handles. Nothing runs until submit(). */
    dispatch: (node, inputs, out, extras) => {
      const spec = specFor(node.pending!.op);
      const attrs = spec.attrs(node.pending!);
      const cfg = spec.cfg(node, attrs, ctx, extras);
      const pipeline = pipelineFor(root, spec, node.shape.dtype, cfg);
      const key =
        spec.memo === false ? undefined : memoKey(node, pipeline as object, inputs, out, extras);
      const cached = key === undefined ? undefined : handleCache.get(key);
      if (cached !== undefined) {
        handles.push(...cached);
        return;
      }
      const encoded = spec.encode({ node, attrs, cfg, pipeline, inputs, out, extras, ctx });
      handles.push(...encoded);
      if (key !== undefined) handleCache.set(key, encoded);
    },
    /** Encodes every queued handle into one pass and submits once. In a
     *  warm-up the submit waits for its pipelines to compile. */
    submit: () => {
      if (handles.length === 0) return;
      const batchTransients = transients.splice(0);
      if (capturing) {
        capturing.push(...handles);
        owned.push(...batchTransients);
      }
      const toDestroy = capturing ? undefined : batchTransients;
      if (mustDefer(handles)) {
        const batch = [...handles];
        submitWhenCompiled(batch, (rb) => submitBatch(batch, rb, toDestroy), toDestroy);
      } else {
        submitBatch(handles, undefined, toDestroy);
      }
      handles.length = 0;
    },
    dropQueued: () => {
      handles.length = 0;
      for (const b of transients.splice(0)) b.destroy();
    },
    /** Copies one concat input the driver could not elide; hwc4 needs a
     *  strided copy. */
    copyInto: (src, dst, srcShape, dstShape, dstBase) => {
      if (srcShape.layout === 'hwc4') {
        const [, h, w] = srcShape.dims! as number[];
        const pElems = h! * w!;
        handles.push(
          copyChHwc4Handle(
            root,
            pipelineFor(root, concatChannelsHwc4Spec, 'f16', undefined),
            {
              pElems,
              srcC4: srcShape.elems / (4 * pElems),
              dstC4: dstShape.elems / (4 * pElems),
              srcOffB: 0,
              dstOffB: dstBase / (4 * pElems),
              nB: srcShape.elems / (4 * pElems),
            },
            { x: narrow(src, 'f16'), out: narrow(dst, 'f16') },
          ),
        );
        return;
      }
      handles.push(
        sliceRowsHandle(
          root,
          pipelineFor(root, reshapeSpec, srcShape.dtype, undefined),
          { total: srcShape.elems, cols: srcShape.elems, start: 0, outBase: dstBase },
          { x: narrowFloat(src, srcShape.dtype), out: narrowFloat(dst, srcShape.dtype) },
          elemFor(srcShape.dtype),
        ),
      );
    },
    releaseValues: (values) => {
      if (frozen) {
        throw new Error(
          'releaseValues: captured targets keep their buffers — a replay-only executor never releases',
        );
      }
      for (const v of values) {
        if (v.state !== 'materialized') continue;
        pool.release(v.buffer, v.shape);
        v.markReleased();
      }
    },
    readback: (buffer, shape) =>
      deferred === undefined
        ? readbackShape(root, buffer, shape)
        : deferred.then(() => readbackShape(root, buffer, shape)),
    readbackMany: (items) =>
      deferred === undefined
        ? readbackShapes(root, items)
        : deferred.then(() => readbackShapes(root, items)),
    readbackManyOnSubmit: (values) => readbacks.request(values),
    readbackOnSubmit: (value) => executor.readbackManyOnSubmit([value]).then((outs) => outs[0]!),
    toArrayFused: (value) => {
      if (value.state === 'materialized') {
        return executor.readback(value.buffer, value.shape);
      }
      const result = executor.readbackOnSubmit(value);
      // Without a handler, the rejection below would surface alongside a throw
      // from the eval itself.
      result.catch(() => undefined);
      try {
        evalValuesWith([value], executor);
      } catch (err) {
        if (readbacks.isPendingFor(value)) readbacks.rejectPending(err);
        throw err;
      }
      return result;
    },
  };
  return executor;
}
