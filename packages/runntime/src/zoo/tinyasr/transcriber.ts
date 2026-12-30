/** TinyASR transcriber: load once, then each transcribe(audio) turns the clip
 *  into log-mel frames on the CPU, encodes them in one submit and runs a beam
 *  search over the result.
 *
 *  The search asks for the joiner's scores in batches, each one submit. The
 *  first rides the encoder's submit.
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
  logitStats,
  reshape,
  RunntimeError,
  slice,
  tensor,
  topk,
  type GpuPerfSink,
  type LazyStateDict,
  type Value,
} from '../../core/internal.ts';
import type { LoadOptions } from '../load.ts';
import { splitIntoChunks, type ChunkOpts } from '../moonshine/chunking.ts';
import { searchTransducer, type Context } from './beam.ts';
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
  /** Wall time of each stage and the submits. The encoder's GPU time counts
   *  as decoding. */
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
  /** Receives the executor's per-submit GPU timings. */
  gpuPerf?: GpuPerfSink;
}

const SAMPLE_RATE = 16_000;
/** Hypotheses the reference keeps, and the tokens topk() gives per row. */
const BEAM = 4;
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
  const { gpuPerf } = perf;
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
      return { encoded, uploads };
    } catch (err) {
      for (const value of uploads) value.buffer.destroy();
      throw err;
    }
  };

  /** The search over `encoded`, which the first batch evaluates. */
  const search = (encoded: Value, language: TinyAsrLanguage) => {
    const output = outputOf(language);
    const cols = output.tokenIds.length;
    return searchTransducer(encoded.shape.dims![0]!, BEAM, async (requests) => {
      const { uploads, upload, rowIds } = uploader();
      /** The row of each context in this batch. */
      const rows = new Map<string, { row: number; context: Context }>();
      const decoderIds = requests.map(({ context }) => {
        const key = context.join();
        const row = rows.get(key)?.row ?? rows.size;
        rows.set(key, { row, context });
        return row;
      });
      try {
        const contexts = [...rows.values()].map((r) => r.context);
        const logits = model.joiner.logits(
          encoded,
          rowIds(requests.map((r) => r.frame)),
          upload(model.decoder.rows(contexts), [contexts.length, cfg.decoderDim], 'f32'),
          rowIds(decoderIds),
          output,
        );
        const best = topk(logits, BEAM);
        const stats = logitStats(logits, { blocks: 1, block: cols, argmaxCols: cols });
        const readback = ex.readbackManyOnSubmit([best, stats]);
        evalValues([best, stats, encoded], ex);
        const [bestData, statsData] = await readback;
        ex.releaseValues([best, stats]);
        return requests.map((_, i) => {
          const row = bestData!.subarray(i * 2 * BEAM, (i + 1) * 2 * BEAM);
          // Shares of the best few. One that rounds to 0 is never written.
          const shares = row.subarray(BEAM).filter((share) => share > 0);
          const bestLogp = statsData![2 * i + 1]!;
          return {
            tokens: Array.from(shares, (_share, k) => output.tokenIds[row[k]!]!),
            logps: Array.from(shares, (share) => bestLogp + Math.log(share / shares[0]!)),
          };
        });
      } finally {
        for (const value of uploads) value.buffer.destroy();
      }
    });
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
      const { ids, logp, batches } = await search(encoded, language);
      return {
        ids,
        text: tokenizer.decode(ids),
        logp,
        timings: {
          fbankMs: melAt - start,
          encodeMs: encodedAt - melAt,
          decodeMs: performance.now() - encodedAt,
          submits: batches,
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
