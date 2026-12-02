/** The GPU side of MobileNetV4 image classification: weights in, a function
 *  from one normalized image to the class logits out. Used by the
 *  transformers.js plugin. */

import {
  defaultRoot,
  evalValues,
  gpuExecutor,
  materialized,
  RunntimeError,
  tensor3d,
  uploadF32,
  warmUp,
  withAsyncCompile,
  writeF32,
  type F32Buffer,
  type LazyStateDict,
} from '../../core/internal.ts';
import { checkpointMismatch } from '../errors.ts';
import { MOBILENETV4_CONV_S, type Mnv4Config } from './config.ts';
import { MobileNetV4Model } from './model.ts';
import type { ModelLoadOptions } from '../load.ts';

export interface Classifier {
  readonly inputSize: number;
  readonly numClasses: number;
  run(pixels: Float32Array): Promise<Float32Array>;
  /** Records one forward into `encoder`. `fill` records what writes the
   *  `[3, size, size]` input, `read` what reads the `[numClasses]` logits.
   *  Nothing is submitted. */
  encode(
    encoder: GPUCommandEncoder,
    fill: (input: F32Buffer) => void,
    read: (logits: F32Buffer) => void,
  ): void;
  dispose(): void;
}

const mismatch = (message: string) => checkpointMismatch('mobilenetv4 weights', message);

export function assertCheckpoint(sd: LazyStateDict, cfg: Mnv4Config): void {
  const stem = sd.tensors.get('conv_stem.weight');
  if (!stem) throw mismatch('not a timm MobileNetV4 checkpoint (no conv_stem.weight)');
  if (stem.shape[0] !== cfg.stemOut) {
    throw mismatch(`stem has ${stem.shape[0]} channels, expected ${cfg.stemOut}`);
  }
  const head = sd.tensors.get('classifier.weight');
  if (!head) throw mismatch('no classifier.weight');
  if (head.shape[0] !== cfg.numClasses || head.shape[1] !== cfg.headHidden) {
    throw mismatch(
      `classifier is [${head.shape}], expected [${cfg.numClasses}, ${cfg.headHidden}]`,
    );
  }
}

export async function createClassifier(
  sd: LazyStateDict,
  opts: ModelLoadOptions & { cfg?: Mnv4Config } = {},
): Promise<Classifier> {
  const root = defaultRoot();
  const cfg = opts.cfg ?? MOBILENETV4_CONV_S;
  assertCheckpoint(sd, cfg);
  const model = new MobileNetV4Model(cfg, { root });
  const size = cfg.inputSize;
  const ex = gpuExecutor(root);
  const buffer = uploadF32(root, new Float32Array(3 * size * size));
  let disposed = false;
  const dispose = () => {
    disposed = true;
    model.dispose();
    buffer.destroy();
    ex.dispose();
  };
  try {
    await model.loadStateDict(sd, { onProgress: opts.onProgress });
    const input = materialized(tensor3d(3, size, size), buffer);
    const record = () =>
      ex.captureFrame(() => {
        const logits = model.forward(input);
        evalValues([logits], ex);
        return logits;
      });
    // The recording submit is the pipelines' first use, so it is warm-up work.
    const cap = opts.warmUp !== false ? withAsyncCompile(root.device, record) : record();
    // encode() is safe from the first call: the recorded pipelines are compiled.
    await cap.ready;
    let queue: Promise<unknown> = Promise.resolve();
    const run = (pixels: Float32Array) => {
      if (disposed)
        return Promise.reject(new RunntimeError('RESOURCE_DISPOSED', 'classifier is disposed'));
      const job = queue.then(() => {
        writeF32(root, buffer, pixels);
        const out = ex.readbackOnSubmit(cap.targets);
        cap.replay();
        return out;
      });
      queue = job.catch(() => undefined);
      return job;
    };
    const encode: Classifier['encode'] = (encoder, fill, read) => {
      fill(buffer);
      cap.encodeReplay(encoder);
      // forward() ends in astype(..., 'f32'), so the logits are f32.
      read(cap.targets.buffer as F32Buffer);
    };
    if (opts.warmUp !== false) {
      await warmUp(root.device, () => run(new Float32Array(3 * size * size)));
    }
    return { inputSize: size, numClasses: cfg.numClasses, run, encode, dispose };
  } catch (err) {
    dispose();
    throw err;
  }
}
