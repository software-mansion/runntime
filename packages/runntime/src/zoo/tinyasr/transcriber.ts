/** TinyASR transcriber: load once, then each transcribe(audio) turns the clip
 *  into log-mel frames on the CPU, encodes them in one submit and runs a beam
 *  search over the result.
 *
 *  The search needs the joiner's logits for each hypothesis at each frame,
 *  which depend on its last two tokens alone. Each submit computes them for
 *  the contexts of the live hypotheses over the next few frames, and the CPU
 *  searches on until a hypothesis has a context or a frame it lacks.
 *
 *  Clips past the length the model is used at are cut on quiet moments, and
 *  every piece is an utterance of its own. Calls share the executor, so
 *  transcribe() runs them one at a time. */

import type { TgpuRoot } from 'typegpu';
import {
  cat,
  defaultRoot,
  evalValues,
  gpuExecutor,
  reshape,
  RunntimeError,
  slice,
  tensor,
  type GpuPerfSink,
  type LazyStateDict,
  type Value,
} from '../../core/internal.ts';
import type { LoadOptions } from '../load.ts';
import { splitIntoChunks, type ChunkOpts } from '../moonshine/chunking.ts';
import { TransducerBeamSearch } from './beam.ts';
import { vocabOf, type TinyAsrLanguage } from './config.ts';
import { relativePositions } from './encoder.ts';
import { createFbank, MEL_BINS } from './fbank.ts';
import { TinyAsrModel, type LanguageOutput } from './model.ts';
import type { TinyAsrTokenizer } from './tokenizer.ts';

/** What one transcription gives. */
export interface TinyAsrResult {
  ids: number[];
  text: string;
  /** Log-probability of the ids: finite, or the device computes garbage. */
  logp: number;
  /** Wall time of each stage, and the submits of the search. */
  timings: { fbankMs: number; encodeMs: number; decodeMs: number; submits: number };
}

/** A loaded TinyASR model. */
export interface TinyAsrTranscriber {
  /** Mono samples at 16 kHz to text. Calls run one at a time. */
  transcribe(audio: Float32Array, language: TinyAsrLanguage): Promise<TinyAsrResult>;
  /** Frees the weights and the executor. */
  dispose(): void;
}

/** Tuning and measuring hooks for benchmarks. */
export interface TinyAsrPerf {
  /** Frames of logits per submit. */
  window?: number;
  /** Hypotheses the search keeps. 1 is greedy. */
  beam?: number;
  /** Receives the executor's per-submit GPU timings. */
  gpuPerf?: GpuPerfSink;
}

const SAMPLE_RATE = 16_000;
/** Hypotheses the reference keeps. */
const BEAM = 4;
/** Frames of logits per submit, 40 ms each. */
const WINDOW = 16;
/** Silence the reference puts after an utterance: the model writes its last
 *  punctuation once it has heard a pause. */
const TAIL_SECONDS = 0.8;
/** Longest piece before a split, the reference's cap. */
const CHUNKING: ChunkOpts = { maxSeconds: 20, searchSeconds: 5, sampleRate: SAMPLE_RATE };

/** Loads the checkpoint `sd`, its encoder in `weightDtype`, f32 by default.
 *  Throws CHECKPOINT_MISMATCH for a file of another model. */
export async function createTinyAsrTranscriber(
  sd: LazyStateDict,
  tokenizer: TinyAsrTokenizer,
  opts: {
    weightDtype?: 'f32' | 'f16';
    onProgress?: LoadOptions['onProgress'];
    perf?: TinyAsrPerf;
  } = {},
): Promise<TinyAsrTranscriber> {
  const root = defaultRoot();
  const model = new TinyAsrModel();
  if (opts.weightDtype === 'f16') model.half(root);
  try {
    await model.loadStateDict(sd, { root, onProgress: opts.onProgress });
  } catch (err) {
    model.dispose();
    throw err;
  }
  return transcriberOf(model, root, tokenizer, opts.perf);
}

/** The transcriber of a loaded model, which it owns from here on. */
export function transcriberOf(
  model: TinyAsrModel,
  root: TgpuRoot,
  tokenizer: TinyAsrTokenizer,
  perf: TinyAsrPerf = {},
): TinyAsrTranscriber {
  const { cfg } = model;
  const { window = WINDOW, beam: width = BEAM, gpuPerf } = perf;
  const dtype = model.lang_embed.weight.shape.dtype === 'f16' ? 'f16' : 'f32';
  const ex = gpuExecutor(root, { perf: gpuPerf });
  const fbank = createFbank();

  const languages = new Map<TinyAsrLanguage, LanguageOutput & { tokenIds: number[] }>();
  /** The output layer's columns for `language`, cut on its first use. */
  const outputOf = (language: TinyAsrLanguage) => {
    const known = languages.get(language);
    if (known) return known;
    const { sharedTokens, languageTokens } = cfg;
    const start = sharedTokens + cfg.languages.indexOf(language) * languageTokens;
    const { weight, bias } = model.joiner.output_linear;
    const cut = (x: Value) =>
      cat([slice(x, 1, 0, sharedTokens), slice(x, 1, start, start + languageTokens)], 1);
    const output = {
      weight: cut(weight.value),
      bias: cut(reshape(bias!.value, [1, vocabOf(cfg)])),
      tokenIds: [
        ...Array.from({ length: sharedTokens }, (_, i) => i),
        ...Array.from({ length: languageTokens }, (_, i) => start + i),
      ],
    };
    evalValues([output.weight, output.bias], ex);
    languages.set(language, output);
    return output;
  };

  /** Uploads of one submit, collected for whoever frees them. */
  const uploader = () => {
    const uploads: Value[] = [];
    const upload = (data: Float32Array, dims: number[], as: 'f32' | 'f16') => {
      const value = tensor(root, data, { elems: data.length, dtype: as, dims });
      uploads.push(value);
      return value;
    };
    const rowIds = (ids: readonly number[]) => upload(Float32Array.from(ids), [ids.length], 'f32');
    return { uploads, upload, rowIds };
  };

  const encode = (mel: Float32Array, language: TinyAsrLanguage) => {
    const { uploads, upload, rowIds } = uploader();
    // Stacks at the same frame rate read the same rows.
    const rows = new Map<number, Value>();
    const positions = (frames: number) => {
      const dim = cfg.positionFeatures;
      const value =
        rows.get(frames) ?? upload(relativePositions(frames, dim), [2 * frames - 1, dim], dtype);
      rows.set(frames, value);
      return value;
    };
    try {
      const encoded = model.encode(
        upload(mel, [1, mel.length / MEL_BINS, MEL_BINS], 'f32'),
        cfg.languages.indexOf(language),
        { positions, rowIds },
      );
      evalValues([encoded], ex);
      return { encoded, uploads };
    } catch (err) {
      for (const value of uploads) value.buffer.destroy();
      throw err;
    }
  };

  /** The search over `encoded`, and the submits it took. */
  const search = async (encoded: Value, language: TinyAsrLanguage) => {
    const output = outputOf(language);
    const beam = new TransducerBeamSearch(width, output.tokenIds);
    const frames = encoded.shape.dims![0]!;
    const cols = output.tokenIds.length;
    let submits = 0;
    /** Logits by context, for the frames from `from` on. */
    const known = new Map<string, { from: number; logits: Float32Array }>();
    const rowAt = (context: readonly number[], frame: number) => {
      const entry = known.get(context.join());
      if (!entry) return undefined;
      const at = (frame - entry.from) * cols;
      return at < entry.logits.length ? entry.logits.subarray(at, at + cols) : undefined;
    };
    for (let frame = 0; frame < frames; frame++) {
      const { contexts } = beam;
      const missing = new Map(
        contexts.filter((c) => !rowAt(c, frame)).map((c) => [c.join(), c] as const),
      );
      if (missing.size > 0) {
        const to = Math.min(frame + window, frames);
        const { uploads, upload, rowIds } = uploader();
        try {
          const contextRows = model.decoder.rows([...missing.values()]);
          const decoderRows = upload(contextRows, [missing.size, cfg.decoderDim], 'f32');
          const pending = model.joiner.logits(encoded, frame, to, decoderRows, output, rowIds);
          const readback = ex.readbackOnSubmit(pending);
          evalValues([pending], ex);
          const logits = await readback;
          ex.releaseValues([pending]);
          const perContext = (to - frame) * cols;
          for (const [i, key] of [...missing.keys()].entries()) {
            const own = logits.subarray(i * perContext, (i + 1) * perContext);
            known.set(key, { from: frame, logits: own });
          }
        } finally {
          for (const value of uploads) value.buffer.destroy();
        }
        submits++;
      }
      beam.advance(contexts.map((c) => rowAt(c, frame)!));
    }
    return { ...beam.result(), submits };
  };

  const transcribePiece = async (
    audio: Float32Array,
    language: TinyAsrLanguage,
  ): Promise<TinyAsrResult> => {
    const start = performance.now();
    const padded = new Float32Array(audio.length + TAIL_SECONDS * SAMPLE_RATE);
    padded.set(audio);
    const mel = fbank(padded);
    const melAt = performance.now();
    const { encoded, uploads } = encode(mel, language);
    const encodedAt = performance.now();
    try {
      const { ids, logp, submits } = await search(encoded, language);
      return {
        ids,
        text: tokenizer.decode(ids),
        logp,
        timings: {
          fbankMs: melAt - start,
          encodeMs: encodedAt - melAt,
          decodeMs: performance.now() - encodedAt,
          submits,
        },
      };
    } finally {
      ex.releaseValues([encoded]);
      // A warm-up submit waits for its pipelines to compile, so the uploads
      // live until a readback has returned.
      for (const value of uploads) value.buffer.destroy();
      ex.trim();
    }
  };

  const transcribeAll = async (audio: Float32Array, language: TinyAsrLanguage) => {
    const results: TinyAsrResult[] = [];
    for (const piece of splitIntoChunks(audio, CHUNKING)) {
      results.push(await transcribePiece(piece, language));
    }
    const sum = (of: (r: TinyAsrResult) => number) => results.reduce((s, r) => s + of(r), 0);
    return {
      ids: results.flatMap((r) => r.ids),
      text: results
        .map((r) => r.text)
        .filter((t) => t.length > 0)
        .join(' '),
      logp: sum((r) => r.logp),
      timings: {
        fbankMs: sum((r) => r.timings.fbankMs),
        encodeMs: sum((r) => r.timings.encodeMs),
        decodeMs: sum((r) => r.timings.decodeMs),
        submits: sum((r) => r.timings.submits),
      },
    };
  };

  let inFlight: Promise<unknown> = Promise.resolve();
  let disposed = false;
  return {
    transcribe(audio, language) {
      if (disposed) {
        return Promise.reject(new RunntimeError('RESOURCE_DISPOSED', 'transcriber is disposed'));
      }
      const job = inFlight.then(() => transcribeAll(audio, language));
      inFlight = job.catch(() => undefined);
      return job;
    },
    dispose() {
      disposed = true;
      for (const { weight, bias } of languages.values()) ex.releaseValues([weight, bias]);
      model.dispose();
      ex.dispose();
    },
  };
}
