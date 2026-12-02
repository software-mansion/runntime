/** Privacy filter detector. Loads the weights once into one EagerModel,
 *  then each detect is one forward pass on the model's own executor. Any
 *  text length runs on the same model, rope tables are computed per call.
 *  Runs on the initRunntime() default device. Dispose frees the weights and
 *  the executor's buffers. */

import {
  defaultRoot,
  gpuExecutor,
  isRunntimeError,
  supportsF16,
  toArray,
  warmUp,
  type LazyStateDict,
  type Value,
} from '../../core/index.ts';
import { checkpointMismatch, messageOf } from '../errors.ts';
import { buildLabelInfo, V2_NER_CLASS_NAMES, ZERO_BIASES, type ViterbiBiases } from './config.ts';
import { createTokenizer } from './tokenizer.ts';
import { ViterbiDecoder } from './viterbi.ts';
import { assembleDetect, type Detector } from './pipeline.ts';
import { EagerModel } from './model.ts';
import { renameExportedNormScales, transformHfPrivacyFilterStateDict } from './stateDictHooks.ts';
import type { ModelLoadOptions } from '../load.ts';

const BLOCKS = 8;
const EXPERTS = 128;
const LOGITS = 33;

/** A model and the executor it runs on. Calls may overlap: each one makes
 *  its uploads, queues its dispatches and submits before it first waits. */
export interface LogitsRunner {
  /** One forward pass: the logits of every token, [T · 33]. */
  logits(tokenIds: readonly number[]): Promise<Float32Array>;
  /** Frees the executor's pooled buffers and the model's weights. */
  dispose(): void;
}

/** A loaded checkpoint, ready to run. */
export interface LoadedPrivacyFilterModel extends LogitsRunner {
  /** How the weights sit on the GPU: 'f16', 'f32', or like 'int8/g64'. */
  weightFormat: string;
}

/** Runs `model` on an executor of its own, and owns the model from here on.
 *  The token count changes from call to call, so each call destroys its
 *  uploads, gives the logits back to the pool and trims it: the pool keeps
 *  only the buffers of the last length. */
export function createLogitsRunner(model: EagerModel): LogitsRunner {
  const ex = gpuExecutor(defaultRoot());
  return {
    async logits(tokenIds) {
      const inputs = model.inputs(tokenIds);
      let out: Value | undefined;
      try {
        out = model.forward(inputs);
        return await toArray(out, ex);
      } finally {
        if (out) ex.releaseValues([out]);
        inputs.x.buffer.destroy();
        inputs.cos.buffer.destroy();
        inputs.sin.buffer.destroy();
        ex.trim();
      }
    },
    dispose() {
      ex.dispose();
      model.dispose();
    },
  };
}

const mismatch = (message: string) => checkpointMismatch('privacy-filter weights', message);

/** Loads a Privacy Filter checkpoint onto the initRunntime() default device
 *  and returns its runner. Takes the Hub file, with transformers tensor
 *  names and no metadata, or an exported one, unquantized or int8 / int4.
 *  Unquantized weights run in f16 where the device has `shader-f16`. Makes
 *  one warm-up call unless `opts.warmUp` is false. Throws a RunntimeError
 *  `CHECKPOINT_MISMATCH` when the file is not a Privacy Filter checkpoint. */
export async function loadPrivacyFilterModel(
  sd: LazyStateDict,
  opts: ModelLoadOptions = {},
): Promise<LoadedPrivacyFilterModel> {
  const device = defaultRoot().device;
  // The Hub file has no model metadata and transformers tensor names, so
  // map them. Exported files carry the metadata and our names already.
  if (sd.metadata['model'] === undefined) {
    try {
      transformHfPrivacyFilterStateDict(sd);
    } catch (err) {
      if (isRunntimeError(err)) throw err;
      throw mismatch(messageOf(err));
    }
  } else {
    renameExportedNormScales(sd);
  }
  if (sd.metadata['model'] !== 'privacy-filter') {
    throw mismatch(`file is for model '${sd.metadata['model']}', expected 'privacy-filter'`);
  }
  let quantization: { bits: 8 | 4; groupSize: number } | undefined;
  if (sd.metadata['quantization']) {
    try {
      quantization = JSON.parse(sd.metadata['quantization']) as { bits: 8 | 4; groupSize: number };
    } catch {
      throw mismatch(`malformed quantization metadata '${sd.metadata['quantization']}'`);
    }
    if ((quantization.bits !== 8 && quantization.bits !== 4) || !(quantization.groupSize > 0)) {
      throw mismatch(
        `unsupported quantization ${JSON.stringify(quantization)}, expected bits 8|4 and a positive groupSize`,
      );
    }
  }
  const weightFormat: 'f32' | 'quantInt8' | 'quantInt4' = quantization
    ? quantization.bits === 4
      ? 'quantInt4'
      : 'quantInt8'
    : 'f32';
  // Vocab comes from the checkpoint: embedding.weight is [vocab, hidden].
  const embedding = sd.tensors.get('embedding.weight');
  if (!embedding) throw mismatch("missing 'embedding.weight' tensor");
  const vocab = embedding.shape[0];
  if (embedding.shape.length !== 2 || vocab === undefined || vocab <= 0) {
    throw mismatch(
      `embedding.weight has shape ${JSON.stringify(embedding.shape)}, expected [vocab, hidden]`,
    );
  }
  const model = new EagerModel({
    blocks: BLOCKS,
    experts: EXPERTS,
    vocab,
    logits: LOGITS,
    weightFormat,
    groupSize: quantization?.groupSize,
  });
  // Unquantized weights run in half precision: the checkpoint is F16 on disk,
  // so this is the zero-copy load path and half the GPU memory. Quantized
  // formats carry their own narrowing and stay as they are.
  const halved = weightFormat === 'f32' && supportsF16();
  if (halved) model.half();
  const formatLabel = quantization
    ? `int${quantization.bits}/g${quantization.groupSize}`
    : halved
      ? 'f16'
      : 'f32';
  const runner = createLogitsRunner(model);
  try {
    await model.loadStateDict(sd, { onProgress: opts.onProgress });
    if (opts.warmUp !== false) await warmUp(device, () => runner.logits([1000]));
  } catch (err) {
    runner.dispose();
    throw err;
  }
  return { ...runner, weightFormat: formatLabel };
}

/** Loads a Privacy Filter checkpoint as loadPrivacyFilterModel does and
 *  puts the tokenizer and the Viterbi decoder around it: `detect(text)` is
 *  one forward pass and returns the spans found. `opts.biases` are added to
 *  the decoder's transition scores, all zero by default. `dispose()` frees
 *  the weights and the executor's buffers. */
export async function createDetector(
  sd: LazyStateDict,
  opts: ModelLoadOptions & { biases?: ViterbiBiases } = {},
): Promise<Detector> {
  const device = defaultRoot().device;
  const { logits, weightFormat, dispose } = await loadPrivacyFilterModel(sd, opts);
  const tokenizer = createTokenizer();
  const info = buildLabelInfo(V2_NER_CLASS_NAMES);
  const decoder = new ViterbiDecoder(info, opts.biases ?? ZERO_BIASES);
  return {
    tokenizer,
    weightFormat,
    detect: assembleDetect({
      device,
      tokenizer,
      info,
      decoder,
      logits,
    }),
    dispose,
  };
}
