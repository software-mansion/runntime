/** Speech to text task: 16 kHz mono audio in, as a clip or live from the
 *  microphone, text out. Runs Moonshine (English), Whisper (99 languages) or
 *  TinyASR (English, Spanish, Italian, Portuguese) on the initRunntime()
 *  device. */

import {
  createResourceScope,
  defaultRoot,
  RunntimeError,
  supportsF16,
  warmUp,
  type LazyStateDict,
} from '../../../core/internal.ts';
import {
  fetchJson,
  openWeights,
  throwIfAborted,
  type LoadOptions,
  type ModelPath,
} from '../../load.ts';
import { asLoadError, rethrowRunError } from '../../errors.ts';
import { models } from '../../models.ts';
import { analyzeSegment } from '../../moonshine/segmenter.ts';
import { createMoonshineTokenizer } from '../../moonshine/tokenizer.ts';
import { createTranscriber } from '../../moonshine/transcriber.ts';
import { createTranscriber as createStreamingTranscriber } from '../../moonshine-streaming/transcriber.ts';
import { TINYASR_EN_ES_IT_PT, vocabOf, type TinyAsrLanguage } from '../../tinyasr/config.ts';
import { createTinyAsrTokenizer } from '../../tinyasr/tokenizer.ts';
import { createTinyAsrTranscriber } from '../../tinyasr/transcriber.ts';
import { END_OF_TEXT, LANGUAGE_TOKENS, type WhisperLanguage } from '../../whisper/config.ts';
import { createWhisperTokenizer } from '../../whisper/tokenizer.ts';
import { createWhisperTranscriber } from '../../whisper/transcriber.ts';
import { SPEECH_SAMPLE_RATE } from './audioInput.ts';

/** New audio between two transcriptions of the sentence being spoken. */
const TICK_SAMPLES = SPEECH_SAMPLE_RATE / 2;
/** Speech this long commits even without a pause. */
const MAX_SEGMENT_SECONDS = 15;
/** Decode budget of a preview, 1.5x Moonshine's default. A preview
 *  often ends mid-word, so the default cuts good text before its EOS. */
const PREVIEW_TOKENS_PER_SECOND = 10;

/** The languages each model family transcribes, as Whisper's codes. */
export interface SpeechLanguagesByArch {
  moonshine: 'en';
  'moonshine-streaming': 'en';
  whisper: WhisperLanguage;
  tinyasr: TinyAsrLanguage;
}

/** The model families. Each has its own weights and decoder. */
export type SpeechToTextArch = keyof SpeechLanguagesByArch;

/** A language the family `A` transcribes, of any family when `A` is not
 *  given. */
export type SpeechLanguage<A extends SpeechToTextArch = SpeechToTextArch> =
  SpeechLanguagesByArch[A];

/** Options of one transcription or stream on a model of the family `A`. */
export interface SpeechOptions<A extends SpeechToTextArch = SpeechToTextArch> {
  /** The language spoken. Default `en`. */
  readonly language?: SpeechLanguage<A>;
}

/** What to load. Every field is optional; a missing one comes from the
 *  family's default entry in models.speechToText. TinyASR has no entry, so it
 *  needs both paths. */
export interface SpeechToTextModel {
  /** The family the weights belong to. Default `moonshine`. */
  readonly arch?: SpeechToTextArch;
  /** The safetensors checkpoint. */
  readonly modelPath?: ModelPath;
  /** The Hugging Face tokenizer.json, on TinyASR its tokens.json. */
  readonly tokenizerPath?: string;
  /** Precision on the GPU. `f16` runs the model in half precision,
   *  weights and activations, for half the memory traffic; the text stays
   *  the same. Needs a device with `shader-f16`. Default: `f16` where the
   *  device has it, `f32` elsewhere. Either loads any weight file. */
  readonly dtype?: 'f32' | 'f16';
}

/** One update of a live stream: the whole transcript so far. */
export interface SpeechStreamUpdate {
  /** The sentences the speaker finished. Each ended in a pause. */
  readonly committed: string;
  /** The sentence being spoken now. It changes until it commits. */
  readonly nonCommitted: string;
}

/** The runner of a model of the family `A`, which sets the languages its
 *  calls take. */
export interface SpeechToText<A extends SpeechToTextArch = SpeechToTextArch> {
  /** Mono samples at 16 kHz in, the spoken text out. Long clips are split
   *  on quiet moments. On Moonshine, a clip shorter than one model frame
   *  gives ''. Throws INVALID_ARGUMENT for a language the model does not
   *  speak. */
  transcribe(audio: Float32Array, options?: SpeechOptions<A>): Promise<string>;
  /** Starts live transcription: feed samples with streamInsert, read the
   *  updates here. An update comes when the text changes; the iterator
   *  ends after streamStop or dispose. One stream at a time. */
  stream(options?: SpeechOptions<A>): AsyncIterable<SpeechStreamUpdate>;
  /** Adds microphone samples, mono at 16 kHz, to the open stream. */
  streamInsert(samples: Float32Array): void;
  /** Commits what is left in the open stream and ends its iterator. */
  streamStop(): void;
  /** Frees the weights and every GPU buffer the runner holds. */
  dispose(): void;
}

/** The audio of one live stream. */
interface Session {
  language: SpeechLanguage;
  /** The sentence being spoken, as inserted chunks. */
  chunks: Float32Array[];
  /** Samples in chunks. */
  length: number;
  /** Samples inserted since the last transcription. */
  fresh: number;
  stopped: boolean;
  /** Resumes the stream loop, set while it waits for audio. */
  wake: () => void;
}

/** One loaded model behind the runner: audio and a language in, the
 *  text out. `ended` is false when the decoder ran into its token cap. */
interface Transcriber {
  readonly minSamples: number;
  transcribe(
    audio: Float32Array,
    language: SpeechLanguage,
    tokensPerSecond?: number,
  ): Promise<{ text: string; ended: boolean }>;
  /** Transcribes `silence` for numbers of the model that are finite and not
   *  all zero on a device that runs it right. */
  probe(silence: Float32Array): Promise<number[]>;
  dispose(): void;
}

/** Loads the weights and the tokenizer of `arch`. */
async function loadTranscriber(
  arch: SpeechToTextArch,
  sd: LazyStateDict,
  tokenizerJson: unknown,
  opts: { weightDtype: 'f32' | 'f16'; onProgress: LoadOptions['onProgress'] },
): Promise<Transcriber> {
  if (arch === 'whisper') {
    const whisper = await createWhisperTranscriber(sd, createWhisperTokenizer(tokenizerJson), opts);
    return {
      // The 30 s window pads a clip of any length.
      minSamples: 0,
      transcribe: async (audio, language, tokensPerSecond) => {
        const { ids, text } = await whisper.transcribe(audio, language, tokensPerSecond);
        return { text, ended: ids.at(-1) === END_OF_TEXT };
      },
      probe: async (silence) => (await whisper.transcribe(silence, 'en')).ids,
      dispose: () => whisper.dispose(),
    };
  }
  if (arch === 'tinyasr') {
    const tokenizer = createTinyAsrTokenizer(tokenizerJson, vocabOf(TINYASR_EN_ES_IT_PT));
    const tinyasr = await createTinyAsrTranscriber(sd, tokenizer, opts);
    return {
      // Silence after the clip makes one of any length long enough.
      minSamples: 0,
      transcribe: async (audio, language) => {
        const { text } = await tinyasr.transcribe(audio, tinyAsrLanguage(language));
        // At most one token per frame, so the audio's end is the text's end.
        return { text, ended: true };
      },
      // Silence has no ids.
      probe: async (silence) => [(await tinyasr.transcribe(silence, 'en')).logp],
      dispose: () => tinyasr.dispose(),
    };
  }
  const tokenizer = createMoonshineTokenizer(tokenizerJson);
  const make = arch === 'moonshine' ? createTranscriber : createStreamingTranscriber;
  const moonshine = await make(sd, tokenizer, opts);
  return {
    minSamples: moonshine.minSamples,
    transcribe: async (audio, _language, tokensPerSecond) => {
      const { ids, text } = await moonshine.transcribe(audio, tokensPerSecond);
      return { text, ended: ids.at(-1) === tokenizer.eosId };
    },
    probe: async (silence) => (await moonshine.transcribe(silence)).ids,
    dispose: () => moonshine.dispose(),
  };
}

/** Loads the checkpoint and the tokenizer, warms every GPU path once, and
 *  returns the runner. With no config, loads Moonshine tiny from the
 *  Hugging Face Hub. The runner's calls take the languages of `config.arch`:
 *  of Moonshine when the config has none, of every family when the config
 *  is typed as a SpeechToTextModel. */
export async function createSpeechToText<A extends SpeechToTextArch = 'moonshine'>(
  config: SpeechToTextModel & { readonly arch?: A } = {},
  opts: LoadOptions = {},
): Promise<SpeechToText<A>> {
  const scope = createResourceScope();
  try {
    const device = defaultRoot().device;
    const arch = config.arch ?? 'moonshine';
    const defaults = {
      moonshine: models.speechToText.MOONSHINE.TINY.DEFAULT,
      'moonshine-streaming': models.speechToText.MOONSHINE_STREAMING.TINY.DEFAULT,
      whisper: models.speechToText.WHISPER.SMALL.DEFAULT,
      tinyasr: { modelPath: undefined, tokenizerPath: undefined },
    }[arch];
    const {
      modelPath = defaults.modelPath,
      tokenizerPath = defaults.tokenizerPath,
      dtype = supportsF16() ? 'f16' : 'f32',
    } = config;
    if (modelPath === undefined || tokenizerPath === undefined) {
      throw new RunntimeError(
        'INVALID_ARGUMENT',
        `createSpeechToText: arch '${arch}' has no default weights, pass modelPath and tokenizerPath`,
      );
    }

    // One cache key per file, using the whole path so same-named files of two
    // sizes stay apart. Bump the version to invalidate.
    const cacheId = (path: ModelPath) =>
      typeof path === 'string' ? `${arch}-v1/${path.replace(/^https?:\/\//, '')}` : undefined;
    const sd = await openWeights(modelPath, {
      ...opts,
      cacheId: opts.cacheId ?? cacheId(modelPath),
    });
    const tokenizerJson = await fetchJson(tokenizerPath, {
      ...opts,
      cacheId: cacheId(tokenizerPath),
    });

    throwIfAborted(opts.signal);
    const transcriber = scope.track(
      await loadTranscriber(arch, sd, tokenizerJson, {
        weightDtype: dtype,
        onProgress: opts.onProgress,
      }),
    );

    // Compiles the kernels, and turns a GPU error into one load error.
    throwIfAborted(opts.signal);
    if (opts.warmUp !== false) {
      await warmUp(device, async () => {
        const silence = new Float32Array(SPEECH_SAMPLE_RATE);
        return Float32Array.from(await transcriber.probe(silence));
      });
    }

    let disposed = false;
    // Calls run one after another: the model reuses its caches between clips.
    let queue: Promise<unknown> = Promise.resolve();
    const enqueue = (audio: Float32Array, language: SpeechLanguage, tokensPerSecond?: number) => {
      const run = queue.then(() => transcriber.transcribe(audio, language, tokensPerSecond));
      queue = run.catch(() => undefined);
      return run.catch(rethrowRunError);
    };

    let live: Session | undefined;
    // Waits for new audio, transcribes the sentence from its start, and
    // commits on a pause. Audio arriving mid-transcription joins the next.
    async function* liveLoop(session: Session): AsyncIterable<SpeechStreamUpdate> {
      let last: SpeechStreamUpdate = { committed: '', nonCommitted: '' };
      try {
        while (true) {
          if (!session.stopped && session.fresh < TICK_SAMPLES) {
            await new Promise<void>((resolve) => {
              session.wake = resolve;
            });
            continue;
          }
          const final = session.stopped;
          session.fresh = 0;
          const audio = concat(session.chunks, session.length);
          const segment = analyzeSegment(audio, {
            sampleRate: SPEECH_SAMPLE_RATE,
            maxSegmentSeconds: MAX_SEGMENT_SECONDS,
          });
          const commit = final || segment.shouldFinalize;
          let text = '';
          if (segment.hasSpeech && audio.length >= transcriber.minSamples) {
            const result = await enqueue(
              audio,
              session.language,
              commit ? undefined : PREVIEW_TOKENS_PER_SECOND,
            );
            text = result.text.trim();
            // On audio cut mid-word the model can loop: it runs into the token
            // cap, or repeats a phrase. Such a preview is not
            // shown, the previous one stays until the next tick.
            const looped = !result.ended || repeatsPhrase(text);
            if (!commit && looped) text = last.nonCommitted;
          } else if (segment.seconds >= MAX_SEGMENT_SECONDS) {
            // Silence is never transcribed, so only its last second stays.
            keepTail(session, SPEECH_SAMPLE_RATE);
          }
          let committed = last.committed;
          if (commit) {
            if (text) committed = committed ? `${committed} ${text}` : text;
            text = '';
            session.chunks = [];
            session.length = 0;
          }
          if (committed !== last.committed || text !== last.nonCommitted) {
            last = { committed, nonCommitted: text };
            yield last;
          }
          if (final) return;
        }
      } finally {
        if (live === session) live = undefined;
      }
    }

    return {
      async transcribe(audio, options = {}) {
        if (disposed) throw new RunntimeError('RESOURCE_DISPOSED', 'speech to text is disposed');
        if (!(audio instanceof Float32Array)) {
          throw new RunntimeError('INVALID_ARGUMENT', 'transcribe: audio must be a Float32Array');
        }
        const language = languageOf('transcribe', arch, options);
        if (audio.length < transcriber.minSamples) return '';
        return (await enqueue(audio, language)).text;
      },
      stream(options = {}) {
        if (disposed) throw new RunntimeError('RESOURCE_DISPOSED', 'speech to text is disposed');
        if (live)
          throw new RunntimeError('INVALID_ARGUMENT', 'stream: a stream is open, stop it first');
        const language = languageOf('stream', arch, options);
        live = { language, chunks: [], length: 0, fresh: 0, stopped: false, wake: () => {} };
        return liveLoop(live);
      },
      streamInsert(samples) {
        if (!live || live.stopped)
          throw new RunntimeError('INVALID_ARGUMENT', 'streamInsert: no stream is open');
        if (!(samples instanceof Float32Array)) {
          throw new RunntimeError(
            'INVALID_ARGUMENT',
            'streamInsert: samples must be a Float32Array',
          );
        }
        // A copy: recorders reuse the array they hand out.
        live.chunks.push(samples.slice());
        live.length += samples.length;
        live.fresh += samples.length;
        if (live.fresh >= TICK_SAMPLES) live.wake();
      },
      streamStop() {
        if (!live) return;
        live.stopped = true;
        live.wake();
      },
      dispose() {
        disposed = true;
        if (live) {
          // Nothing left to transcribe, so the stream ends without the GPU.
          live.chunks = [];
          live.length = 0;
          live.stopped = true;
          live.wake();
        }
        scope.dispose();
      },
    };
  } catch (err) {
    scope.dispose();
    throw asLoadError(err, opts.signal);
  }
}

/** The language of a call to `call` on a model of `arch`, `en` when the
 *  options name none. Throws INVALID_ARGUMENT for a language the runner does
 *  not know or the model does not speak. */
export function languageOf(
  call: string,
  arch: SpeechToTextArch,
  options: SpeechOptions,
): SpeechLanguage {
  const { language = 'en' } = options;
  if (!Object.hasOwn(LANGUAGE_TOKENS, language)) {
    throw new RunntimeError('INVALID_ARGUMENT', `${call}: unknown language '${language}'`);
  }
  if (arch === 'tinyasr') return tinyAsrLanguage(language, call);
  if (arch !== 'whisper' && language !== 'en') {
    throw new RunntimeError(
      'INVALID_ARGUMENT',
      `${call}: ${arch} transcribes English only, load arch 'whisper' for '${language}'`,
    );
  }
  return language;
}

/** `language` as one TinyASR transcribes. Throws INVALID_ARGUMENT for any
 *  other. */
function tinyAsrLanguage(language: SpeechLanguage, call = 'transcribe'): TinyAsrLanguage {
  const { languages } = TINYASR_EN_ES_IT_PT;
  const found = languages.find((l) => l === language);
  if (found) return found;
  throw new RunntimeError(
    'INVALID_ARGUMENT',
    `${call}: tinyasr transcribes ${languages.join(', ')}, load arch 'whisper' for '${language}'`,
  );
}

/** Joins the chunks into one array of `length` samples. */
function concat(chunks: Float32Array[], length: number): Float32Array {
  const out = new Float32Array(length);
  let at = 0;
  for (const c of chunks) {
    out.set(c, at);
    at += c.length;
  }
  return out;
}

/** True when some three words in a row appear twice. */
function repeatsPhrase(text: string): boolean {
  const words = text.toLowerCase().match(/[\p{L}\p{N}']+/gu) ?? [];
  const seen = new Set<string>();
  for (let i = 0; i + 3 <= words.length; i++) {
    const phrase = words.slice(i, i + 3).join(' ');
    if (seen.has(phrase)) return true;
    seen.add(phrase);
  }
  return false;
}

/** Drops chunks from the front until about `samples` remain. */
function keepTail(session: Session, samples: number): void {
  while (session.chunks.length > 1 && session.length - session.chunks[0]!.length >= samples) {
    session.length -= session.chunks.shift()!.length;
  }
}
