/** RF-DETR Nano on WebGPU with ruNNtime. Implements shared/contract.ts.
 *
 *  One detect() is one command buffer: preprocess pass (reads the input
 *  texture), four replayed ruNNtime stages with three small custom passes
 *  between them, and a copy of the 300 queries' logits and boxes into a
 *  staging buffer. Everything is encoded and submitted before the first
 *  await; only the staging buffer's map is awaited. */

import tgpu from 'typegpu';
import type { TgpuRoot } from 'typegpu';
import {
  bufferSource,
  evalValues,
  fromSafetensors,
  gpuExecutor,
  initRunntime,
  tensor,
  warmUp,
  type RunntimeExecutor,
  type Value,
} from 'runntime/core';
import { createKernels } from './kernels.ts';
import { LABELS } from './labels.ts';
import {
  D_MODEL,
  DEC_HEADS,
  GRID,
  NUM_CLASSES,
  NUM_QUERIES,
  PATCH_DIM,
  RfDetrNano,
  type HalfOptions,
  TOKENS,
  WINDOW_TOKENS,
} from './model.ts';

// ---- shared/contract.ts ----------------------------------------------------

export interface Detection {
  /** Box in SOURCE pixel coordinates (srcWidth x srcHeight), top-left origin. */
  x: number;
  y: number;
  width: number;
  height: number;
  /** COCO class id as used by the model config (id2label key). */
  classId: number;
  /** Human-readable label, e.g. "cat". */
  label: string;
  /** Confidence in [0, 1] (sigmoid of the class logit). */
  score: number;
}

export interface DetectOptions {
  /** Drop detections below this score. Default 0.5. */
  scoreThreshold?: number;
}

export interface Detector {
  /** The device the detector runs on. The demo imports frames on this device. */
  readonly device: GPUDevice;
  /**
   * Run RF-DETR Nano on one frame.
   * `input` is either a GPUExternalTexture (video) or a GPUTexture
   * (rgba8unorm, TEXTURE_BINDING usage, for still images).
   * `srcWidth`/`srcHeight` are the frame's pixel size.
   */
  detect(
    input: GPUExternalTexture | GPUTexture,
    srcWidth: number,
    srcHeight: number,
    options?: DetectOptions,
  ): Promise<Detection[]>;
  /** Free all GPU resources. */
  dispose(): void;
}

export type CreateDetector = (opts?: { device?: GPUDevice }) => Promise<Detector>;

// ---- implementation --------------------------------------------------------

/** The model's raw outputs for one frame. */
export interface RawOutput {
  /** [300, 91] class logits. */
  logits: Float32Array;
  /** [300, 4] boxes, cx cy w h in [0, 1] of the frame. */
  boxes: Float32Array;
}

/** A Detector plus what the check and bench pages read. */
export interface RfDetrDetector extends Detector {
  detectRaw(input: GPUExternalTexture | GPUTexture): Promise<RawOutput>;
  /** ruNNtime dispatches + custom dispatches encoded per frame. */
  readonly dispatchesPerFrame: number;
  /** What the model's weights and activations are stored in. */
  readonly precision: 'f32' | 'f16';
  /** Milliseconds createDetector spent: weights, then pipelines. */
  readonly loadTimings: { weightsMs: number; compileMs: number };
  /** GPU time per ruNNtime kernel, summed by name, slowest first. Needs
   *  `profile: true` at creation (the timestamp-query feature). */
  profile(): Promise<{ name: string; count: number; ms: number; calls: number[] }[] | undefined>;
}

const WEIGHTS_URL = new URL('../weights/rfdetr-nano.safetensors', import.meta.url).href;
const LOGIT_ELEMS = NUM_QUERIES * NUM_CLASSES;
const BOX_ELEMS = NUM_QUERIES * 4;
const DEFAULT_HALF: HalfOptions = { residualF32: false, winograd: true };

/** f16 bits to numbers. */
function halfToFloat(bits: Uint16Array): Float32Array {
  const F16 = (
    globalThis as {
      Float16Array?: new (b: ArrayBufferLike, o: number, n: number) => ArrayLike<number>;
    }
  ).Float16Array;
  if (F16) return Float32Array.from(new F16(bits.buffer, bits.byteOffset, bits.length));
  const out = new Float32Array(bits.length);
  for (let i = 0; i < bits.length; i++) {
    const h = bits[i]!;
    const e = (h >> 10) & 31;
    const m = h & 1023;
    const v = e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (m + 1024) * 2 ** (e - 25);
    out[i] = h & 0x8000 ? -v : v;
  }
  return out;
}

/** The top-300 (query, class) pairs above the threshold, best first, as the
 *  HF post-processor picks them. */
export function postprocess(
  raw: RawOutput,
  srcWidth: number,
  srcHeight: number,
  scoreThreshold = 0.5,
): Detection[] {
  const { logits, boxes } = raw;
  // sigmoid(x) > t  <=>  x > logit(t)
  const minLogit =
    scoreThreshold <= 0
      ? -Infinity
      : scoreThreshold >= 1
        ? Infinity
        : Math.log(scoreThreshold / (1 - scoreThreshold));
  const hits: number[] = [];
  for (let i = 0; i < logits.length; i++) if (logits[i]! > minLogit) hits.push(i);
  hits.sort((a, b) => logits[b]! - logits[a]!);
  return hits.slice(0, NUM_QUERIES).map((i) => {
    const q = Math.floor(i / NUM_CLASSES);
    const classId = i % NUM_CLASSES;
    const w = boxes[q * 4 + 2]!;
    const h = boxes[q * 4 + 3]!;
    return {
      x: (boxes[q * 4]! - w / 2) * srcWidth,
      y: (boxes[q * 4 + 1]! - h / 2) * srcHeight,
      width: w * srcWidth,
      height: h * srcHeight,
      classId,
      label: LABELS[classId] ?? 'N/A',
      score: 1 / (1 + Math.exp(-logits[i]!)),
    };
  });
}

export async function createRfDetr(
  opts: {
    device?: GPUDevice;
    weightsUrl?: string;
    profile?: boolean;
    /** Weight and activation storage. Default 'f32'. */
    precision?: 'f32' | 'f16';
    /** How the f16 model is built; the defaults are the fastest that passed
     *  the check. */
    half?: HalfOptions;
  } = {},
): Promise<RfDetrDetector> {
  const t0 = performance.now();
  const ownsDevice = !opts.device;
  const root: TgpuRoot = opts.device
    ? tgpu.initFromDevice({ device: opts.device })
    : await tgpu.init({
        adapter: { powerPreference: 'high-performance' },
        device: {
          optionalFeatures: opts.profile
            ? ['subgroups', 'shader-f16', 'timestamp-query']
            : ['subgroups', 'shader-f16'],
        },
      });
  const device = root.device;
  initRunntime(root);
  const raw = (v: Value): GPUBuffer => root.unwrap(v.buffer) as GPUBuffer;

  // Weights: one fetch, then uploaded tensor by tensor.
  // The contract's createDetector has no precision option, so a page can also
  // set globalThis.__RFDETR_PRECISION = 'f16' before calling it.
  const wanted =
    opts.precision ?? (globalThis as { __RFDETR_PRECISION?: string }).__RFDETR_PRECISION ?? 'f32';
  const precision = wanted === 'f16' && device.features.has('shader-f16') ? 'f16' : 'f32';
  const model = new RfDetrNano(precision, {
    residualF32: opts.half?.residualF32 ?? DEFAULT_HALF.residualF32,
    winograd: opts.half?.winograd ?? DEFAULT_HALF.winograd,
  }).applyPrecision();
  /** Bytes per element of the stages' inputs and outputs. */
  const eb = precision === 'f16' ? 2 : 4;
  const kernelsReady = createKernels(device, precision);
  const bytes = await (await fetch(opts.weightsUrl ?? WEIGHTS_URL)).arrayBuffer();
  await model.loadStateDict(await fromSafetensors(bufferSource(bytes)), { strict: true });
  const weightsMs = performance.now() - t0;

  // Inputs of the stages, written by the custom passes.
  const zeros = (rows: number, cols: number, dtype: 'f32' | 'f16' = precision) =>
    tensor(new Float32Array(rows * cols), { elems: rows * cols, dtype, dims: [rows, cols] });
  const patches = zeros(TOKENS, PATCH_DIM);
  const refs = zeros(NUM_QUERIES, 4, 'f32');
  const sine = zeros(NUM_QUERIES, 512);
  const sampled = [zeros(NUM_QUERIES, D_MODEL), zeros(NUM_QUERIES, D_MODEL)];
  const logitBytes = LOGIT_ELEMS * eb;
  const deltaBytes = BOX_ELEMS * eb;
  const stagingBytes = logitBytes + deltaBytes + BOX_ELEMS * 4;
  const segmentData = new Float32Array(TOKENS * 2);
  for (let t = 0; t < TOKENS; t++) {
    const start = Math.floor(t / WINDOW_TOKENS) * WINDOW_TOKENS;
    segmentData[2 * t] = start;
    segmentData[2 * t + 1] = start + WINDOW_TOKENS;
  }
  const segments = tensor(segmentData, [TOKENS, 2]);
  const scores = device.createBuffer({ size: GRID * GRID * 4, usage: GPUBufferUsage.STORAGE });
  const owned: Value[] = [patches, refs, sine, ...sampled, segments];

  const executors: RunntimeExecutor[] = [];
  /** Builds one stage's graph, evaluates it once and keeps the recording. */
  function capture<T extends Record<string, Value>>(build: () => T) {
    const ex = gpuExecutor(root);
    executors.push(ex);
    return ex.captureFrame(() => {
      const targets = build();
      evalValues(Object.values(targets), ex);
      return targets;
    });
  }

  const staging: GPUBuffer[] = [];
  const uniforms: GPUBuffer[] = [];
  const kernels = await kernelsReady;
  let encodeFrame: (input: GPUExternalTexture | GPUTexture) => GPUBuffer = () => {
    throw new Error('detector not ready');
  };
  let dispatchesPerFrame = 0;
  let stages: { profileReplay: () => Promise<{ name: string; ns: number }[] | undefined> }[] = [];

  // warmUp compiles the ruNNtime pipelines without blocking the page and
  // fails loudly on a GPU error or an all-zero output.
  await warmUp(device, async () => {
    const a = capture(() => model.encode(patches, segments));
    const b = capture(() => model.decodeStart(sine));
    const c = capture(() => model.decodeMiddle(b.targets.h, sampled[0]!, b.targets.pos));
    const d = capture(() => model.decodeEnd(c.targets.h, sampled[1]!));
    await Promise.all([a.ready, b.ready, c.ready, d.ready]);

    const group = (pipeline: GPUComputePipeline, buffers: GPUBuffer[]) =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
    const scoresGroup = group(kernels.scores, [raw(a.targets.cls), scores]);
    const selectGroup = group(kernels.select, [
      scores,
      raw(a.targets.delta),
      raw(model.refpoint.value),
      raw(refs),
      raw(sine),
    ]);
    const sampleGroups = [b.targets.so, c.targets.so].map((so, layer) => {
      const offset = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(offset, 0, new Uint32Array([layer * D_MODEL, 0, 0, 0]));
      uniforms.push(offset);
      return group(kernels.sample, [
        raw(a.targets.values),
        raw(so),
        raw(refs),
        raw(sampled[layer]!),
        offset,
      ]);
    });
    const textureGroups = new WeakMap<GPUTexture, GPUBindGroup>();
    const patchBuffer = raw(patches);
    const inputGroup = (
      input: GPUExternalTexture | GPUTexture,
    ): [GPUComputePipeline, GPUBindGroup] => {
      if (input instanceof GPUTexture) {
        let g = textureGroups.get(input);
        if (!g) {
          g = device.createBindGroup({
            layout: kernels.preprocessTexture.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: input.createView() },
              { binding: 1, resource: { buffer: patchBuffer } },
            ],
          });
          textureGroups.set(input, g);
        }
        return [kernels.preprocessTexture, g];
      }
      // An external texture lives for one task, so its bind group does too.
      return [
        kernels.preprocessExternal,
        device.createBindGroup({
          layout: kernels.preprocessExternal.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: input },
            { binding: 1, resource: { buffer: patchBuffer } },
          ],
        }),
      ];
    };
    const outputs = [raw(d.targets.logits), raw(d.targets.boxDelta), raw(refs)];
    const sampleWorkgroups = Math.ceil((NUM_QUERIES * DEC_HEADS) / 64);

    encodeFrame = (input) => {
      const [pipeline, bindGroup] = inputGroup(input);
      const encoder = device.createCommandEncoder();
      let pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(48, 48);
      pass.end();

      a.encodeReplay(encoder);
      pass = encoder.beginComputePass();
      pass.setPipeline(kernels.scores);
      pass.setBindGroup(0, scoresGroup);
      pass.dispatchWorkgroups((GRID * GRID) / 64);
      pass.setPipeline(kernels.select);
      pass.setBindGroup(0, selectGroup);
      pass.dispatchWorkgroups((GRID * GRID) / 64);
      pass.end();

      [b, c].forEach((stage, layer) => {
        stage.encodeReplay(encoder);
        pass = encoder.beginComputePass();
        pass.setPipeline(kernels.sample);
        pass.setBindGroup(0, sampleGroups[layer]!);
        pass.dispatchWorkgroups(sampleWorkgroups);
        pass.end();
      });
      d.encodeReplay(encoder);

      const out =
        staging.pop() ??
        device.createBuffer({
          size: stagingBytes,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
      encoder.copyBufferToBuffer(outputs[0]!, 0, out, 0, logitBytes);
      encoder.copyBufferToBuffer(outputs[1]!, 0, out, logitBytes, deltaBytes);
      encoder.copyBufferToBuffer(outputs[2]!, 0, out, logitBytes + deltaBytes, BOX_ELEMS * 4);
      device.queue.submit([encoder.finish()]);
      return out;
    };

    stages = [a, b, c, d];
    // Count the ruNNtime dispatches by replaying into a stand-in encoder.
    let replayed = 0;
    const countingPass = {
      setPipeline() {},
      setBindGroup() {},
      dispatchWorkgroups: () => void replayed++,
      end() {},
    };
    const counter = { beginComputePass: () => countingPass } as unknown as GPUCommandEncoder;
    for (const stage of [a, b, c, d]) stage.encodeReplay(counter);
    dispatchesPerFrame = replayed + 5;

    // One real frame, so the custom pipelines have run too.
    const dummy = device.createTexture({
      size: [16, 16],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: dummy },
      new Uint8Array(16 * 16 * 4).fill(128),
      { bytesPerRow: 64 },
      [16, 16],
    );
    const out = await readRaw(encodeFrame(dummy));
    dummy.destroy();
    return out.logits;
  });
  const compileMs = performance.now() - t0 - weightsMs;

  async function readRaw(out: GPUBuffer): Promise<RawOutput> {
    await out.mapAsync(GPUMapMode.READ);
    const data = out.getMappedRange().slice(0);
    out.unmap();
    staging.push(out);
    const floats = (offset: number, elems: number) =>
      eb === 2
        ? halfToFloat(new Uint16Array(data, offset, elems))
        : new Float32Array(data, offset, elems);
    const logits = floats(0, LOGIT_ELEMS);
    const delta = floats(logitBytes, BOX_ELEMS);
    const ref = new Float32Array(data, logitBytes + deltaBytes, BOX_ELEMS);
    // refine_bboxes: the head predicts a delta on the query's reference box.
    const boxes = new Float32Array(BOX_ELEMS);
    for (let q = 0; q < NUM_QUERIES; q++) {
      const i = q * 4;
      boxes[i] = delta[i]! * ref[i + 2]! + ref[i]!;
      boxes[i + 1] = delta[i + 1]! * ref[i + 3]! + ref[i + 1]!;
      boxes[i + 2] = Math.exp(delta[i + 2]!) * ref[i + 2]!;
      boxes[i + 3] = Math.exp(delta[i + 3]!) * ref[i + 3]!;
    }
    return { logits, boxes };
  }

  let disposed = false;
  return {
    device,
    dispatchesPerFrame,
    precision,
    loadTimings: { weightsMs, compileMs },
    async profile() {
      const byName = new Map<
        string,
        { name: string; count: number; ms: number; calls: number[] }
      >();
      for (const stage of stages) {
        const timings = await stage.profileReplay();
        if (!timings) return undefined;
        for (const t of timings) {
          const e = byName.get(t.name) ?? { name: t.name, count: 0, ms: 0, calls: [] };
          e.calls.push(Math.round(t.ns / 1e3) / 1e3);
          e.count++;
          e.ms += t.ns / 1e6;
          byName.set(t.name, e);
        }
      }
      return [...byName.values()].sort((x, y) => y.ms - x.ms);
    },
    detectRaw(input) {
      // Encoded and submitted here, synchronously; only the map is awaited.
      return readRaw(encodeFrame(input));
    },
    detect(input, srcWidth, srcHeight, options) {
      const pending = readRaw(encodeFrame(input));
      return pending.then((out) => postprocess(out, srcWidth, srcHeight, options?.scoreThreshold));
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const ex of executors) ex.dispose();
      model.dispose();
      for (const v of owned) v.buffer.destroy();
      for (const b of [scores, ...uniforms, ...staging]) b.destroy();
      if (ownsDevice) root.destroy();
    },
  };
}

export const createDetector: CreateDetector = createRfDetr;
