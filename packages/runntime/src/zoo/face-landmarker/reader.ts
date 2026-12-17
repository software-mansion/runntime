/** The GPU side of the face landmark model: the network loaded, and one
 *  submit that crops every face from the image, runs the network on each
 *  crop and reads everything back. Every call submits before it returns, so
 *  calls can overlap. */

import {
  createRegionToChw,
  defaultRoot,
  evalValues,
  gpuExecutor,
  materialized,
  tensor3d,
  uploadF32,
  warmUp,
  withAsyncCompile,
  type F32Buffer,
  type ImageRegion,
  type LazyStateDict,
} from '../../core/internal.ts';
import { IDLE_READBACKS } from '../shared/readbacks.ts';
import type { ModelLoadOptions } from '../load.ts';
import { FaceLandmarksModel } from './model.ts';
import { FACE_INPUT_SIZE, FACE_LANDMARK_COUNT } from './pipeline.ts';

/** What the landmark model read from one crop. */
export interface FaceReading {
  /** x, y and z of the 478 landmarks, each over the crop's side: x and y
   *  from 0 to 1 across the crop, z the depth from the middle of the head,
   *  smaller towards the camera. */
  readonly landmarks: Float32Array;
  /** How sure the model is that the crop holds a face, 0 to 1. */
  readonly presence: number;
}

export interface FaceLandmarksReader {
  /** Reads the landmarks in each of the first `maxFaces` of `regions`,
   *  squares of `source` in its pixels: one reading per region, in their
   *  order. One submit, made before the call returns, and one readback.
   *  Without a region it submits nothing. */
  read(
    source: GPUTexture | GPUExternalTexture,
    regions: readonly ImageRegion[],
  ): Promise<FaceReading[]>;
  dispose(): void;
}

const BYTES = Float32Array.BYTES_PER_ELEMENT;
const LANDMARK_VALUES = 3 * FACE_LANDMARK_COUNT;

/** f32 values one face takes in the readback: the landmarks, then the
 *  presence before its sigmoid. */
const FACE_VALUES = LANDMARK_VALUES + 1;

/** Loads the network from its checkpoint. Needs `shader-f16`. */
export async function createFaceLandmarksReader(
  weights: LazyStateDict,
  opts: ModelLoadOptions & { maxFaces: number },
): Promise<FaceLandmarksReader> {
  const root = defaultRoot();
  const { maxFaces } = opts;
  const model = new FaceLandmarksModel();
  const executor = gpuExecutor(root);
  const input = uploadF32(root, new Float32Array(3 * FACE_INPUT_SIZE * FACE_INPUT_SIZE));
  // As MediaPipe crops: a face's square that leaves the image repeats the
  // image's edge.
  const crops = Array.from({ length: maxFaces }, () =>
    createRegionToChw(root, FACE_INPUT_SIZE, { outside: 'edge' }),
  );
  // Every call in flight reads back through a buffer of its own, so a call
  // can submit before the one before it has read. Up to IDLE_READBACKS are
  // used again once their call is done.
  const readbacks = new Set<GPUBuffer>();
  const idleReadbacks: GPUBuffer[] = [];
  const takeReadback = (): GPUBuffer => {
    const idle = idleReadbacks.pop();
    if (idle) return idle;
    const made = root.device.createBuffer({
      size: maxFaces * FACE_VALUES * BYTES,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    readbacks.add(made);
    return made;
  };
  let disposed = false;
  const dispose = () => {
    disposed = true;
    model.dispose();
    input.destroy();
    for (const crop of crops) crop.dispose();
    // A call in flight rejects: destroy() ends its pending map.
    for (const readback of readbacks) readback.destroy();
    executor.dispose();
  };
  try {
    await model.loadStateDict(weights, { onProgress: opts.onProgress });
    const record = () =>
      executor.captureFrame(() => {
        const out = model.forward(
          materialized(tensor3d(3, FACE_INPUT_SIZE, FACE_INPUT_SIZE), input),
        );
        const targets = [out.landmarks, out.presence];
        evalValues(targets, executor);
        return targets;
      });
    // The recording submit is the pipelines' first use, so it is warm-up work.
    const warm = opts.warmUp !== false;
    const frame = warm ? withAsyncCompile(root.device, record) : record();
    await frame.ready;
    // Every crop shares the two crop pipelines.
    if (warm) await crops[0]!.compile();

    // forward() ends both outputs in toChw to f32.
    const outputs = frame.targets.map((target) => root.unwrap(target.buffer as F32Buffer));
    const outputSizes = [LANDMARK_VALUES, 1];

    /** One submit: the values the network gives for each of `regions`,
     *  FACE_VALUES per region. */
    const run = async (
      source: GPUTexture | GPUExternalTexture,
      regions: readonly ImageRegion[],
    ): Promise<Float32Array> => {
      const staging = takeReadback();
      try {
        // Recorded, given its regions and submitted before anything is
        // awaited: an external texture is alive only until this task ends,
        // and a crop's pass reads the region it has when it is submitted.
        const encoder = root.device.createCommandEncoder();
        regions.forEach((region, face) => {
          crops[face]!.encode(encoder, source, input);
          frame.encodeReplay(encoder);
          let at = face * FACE_VALUES * BYTES;
          outputs.forEach((buffer, i) => {
            encoder.copyBufferToBuffer(buffer, 0, staging, at, outputSizes[i]! * BYTES);
            at += outputSizes[i]! * BYTES;
          });
          crops[face]!.setRegion(region);
        });
        root.device.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        // slice() copies: the mapped range dies with unmap()
        return new Float32Array(staging.getMappedRange(), 0, regions.length * FACE_VALUES).slice();
      } finally {
        // dispose() has destroyed the buffer of a call it found in flight.
        if (!disposed) {
          if (idleReadbacks.length < IDLE_READBACKS) {
            if (staging.mapState === 'mapped') staging.unmap();
            idleReadbacks.push(staging);
          } else {
            readbacks.delete(staging);
            staging.destroy();
          }
        }
      }
    };

    if (warm) {
      // One run of the network, as the siblings make: a device that cannot
      // run it fails here, at load, and not with faces of zeros.
      const blank = root.device.createTexture({
        size: [1, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING,
      });
      try {
        const wholeImage = { xCenter: 0.5, yCenter: 0.5, size: 1, rotation: 0 };
        await warmUp(root.device, () => run(blank, [wholeImage]), 'face landmarks warm-up');
      } finally {
        blank.destroy();
      }
    }

    const read: FaceLandmarksReader['read'] = async (source, regions) => {
      if (regions.length === 0) return [];
      const values = await run(source, regions.slice(0, maxFaces));
      return Array.from({ length: values.length / FACE_VALUES }, (_, face) => {
        const at = face * FACE_VALUES;
        return {
          landmarks: values.subarray(at, at + LANDMARK_VALUES).map((v) => v / FACE_INPUT_SIZE),
          presence: 1 / (1 + Math.exp(-values[at + LANDMARK_VALUES]!)),
        };
      });
    };
    return { read, dispose };
  } catch (err) {
    dispose();
    throw err;
  }
}
