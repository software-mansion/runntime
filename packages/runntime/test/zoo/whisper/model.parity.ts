/** Whisper tiny, base and small against transformers on the same speech,
 *  one reference per weight file. Level A compares the encoder states and
 *  the logits of every decode step past the prompt, the decoder fed the
 *  reference's greedy tokens one at a time through the cached step the
 *  runner decodes with. Level B compares the token each step picks, through
 *  the call the runner picks with, and the text createSpeechToText gives. */
import {
  defaultRoot,
  evalValues,
  gpuExecutor,
  matmul,
  slice,
  supportsF16,
  tensor,
  transpose,
  type Value,
} from '../../../src/core/internal.ts';
import { createSpeechToText, type SpeechToText } from '../../../src/zoo/index.ts';
import { openWeights, type ModelPath } from '../../../src/zoo/load.ts';
import type { SpeechToTextModel } from '../../../src/zoo/tasks/audio/speechToText.ts';
import type { KVCache } from '../../../src/zoo/whisper/attention.ts';
import {
  BEGIN_SUPPRESS_TOKENS,
  END_OF_TEXT,
  LANGUAGE_TOKENS,
  NO_TIMESTAMPS,
  presetFromStateDict,
  START_OF_TRANSCRIPT,
  SUPPRESS_TOKENS,
  TRANSCRIBE,
} from '../../../src/zoo/whisper/config.ts';
import { createLogMel, MEL_BINS, MEL_FRAMES } from '../../../src/zoo/whisper/mel.ts';
import { WhisperModel } from '../../../src/zoo/whisper/model.ts';
import { gpu } from '../../gpu.ts';
import { readJson, reversedWeights, runParity } from '../../parity/harness.ts';
import { measureSpeech, readReference, type Forced } from '../moonshine/parity.ts';
import {
  WHISPER_BASE_INT8_PARITY,
  WHISPER_BASE_PARITY,
  WHISPER_SMALL_INT8_PARITY,
  WHISPER_SMALL_PARITY,
  WHISPER_TINY_INT8_PARITY,
  WHISPER_TINY_PARITY,
} from './parity.manifest.ts';

await gpu();

/** What the reference's tokenizer and generation config give for the
 *  values runntime holds as constants. */
interface ReferenceTokens {
  /** The decoder prompt of each language the reference's clips are in. */
  prompts: Record<string, number[]>;
  special: {
    startOfTranscript: number;
    endOfText: number;
    transcribe: number;
    noTimestamps: number;
  };
  /** The language token of each language runntime transcribes. */
  languages: Record<string, number>;
  suppress: number[];
  beginSuppress: number[];
}

/** Throws when a token constant of src/zoo/whisper/config.ts, or a prompt
 *  built from them in the transcriber's order, is not the reference's. */
function checkTokens(family: string, want: ReferenceTokens): void {
  const { special } = want;
  const pairs: [name: string, got: unknown, want: unknown][] = [
    ['START_OF_TRANSCRIPT', START_OF_TRANSCRIPT, special.startOfTranscript],
    ['END_OF_TEXT', END_OF_TEXT, special.endOfText],
    ['TRANSCRIBE', TRANSCRIBE, special.transcribe],
    ['NO_TIMESTAMPS', NO_TIMESTAMPS, special.noTimestamps],
    // By language, whatever order either side lists them in.
    [
      'LANGUAGE_TOKENS',
      Object.entries(LANGUAGE_TOKENS).sort(),
      Object.entries(want.languages).sort(),
    ],
    ['SUPPRESS_TOKENS', SUPPRESS_TOKENS, want.suppress],
    ['BEGIN_SUPPRESS_TOKENS', BEGIN_SUPPRESS_TOKENS, want.beginSuppress],
    ...Object.entries(LANGUAGE_TOKENS).flatMap(([language, token]): typeof pairs => {
      const prompt = want.prompts[language];
      if (prompt === undefined) return [];
      const built = [START_OF_TRANSCRIPT, token, TRANSCRIBE, NO_TIMESTAMPS];
      return [[`the prompt for ${language}`, built, prompt]];
    }),
  ];
  for (const [name, got, wanted] of pairs) {
    if (JSON.stringify(got) !== JSON.stringify(wanted)) {
      throw new Error(
        `${name} is ${JSON.stringify(got)} in runntime, ${JSON.stringify(wanted)} in the ${family} reference`,
      );
    }
  }
}

/** Logit bias of a suppressed token, as in the transcriber. */
const SUPPRESSED = -1e30;
const logMel = createLogMel();

/** One set of weights loaded twice: the bare model for level A and the
 *  tokens, the public runner for the text. The executor, the self-attention
 *  caches and the suppression biases live as long as the model, as in the
 *  transcriber. */
interface Loaded {
  model: WhisperModel;
  half: boolean;
  runner: SpeechToText;
  ex: ReturnType<typeof gpuExecutor>;
  caches: KVCache[];
  /** Logit bias of every step. */
  suppress: Value;
  /** Logit bias of the step that picks the first token of the text. */
  suppressFirst: Value;
  dispose(): void;
}

async function load(config: SpeechToTextModel, modelPath: ModelPath): Promise<Loaded> {
  const root = defaultRoot();
  const sd = await openWeights(modelPath);
  const model = new WhisperModel(presetFromStateDict(sd));
  const { cfg } = model;
  // An entry with no dtype runs in f16 where the device has it.
  const half = (config.dtype ?? (supportsF16() ? 'f16' : 'f32')) === 'f16';
  try {
    if (half) model.half(root);
    await model.loadStateDict(sd, { root });
    const runner = await createSpeechToText({ ...config, modelPath });
    const ex = gpuExecutor(root);
    const cache = () =>
      tensor(root, new Float32Array(cfg.decPositions * cfg.dModel), {
        elems: cfg.decPositions * cfg.dModel,
        dtype: half ? 'f16' : 'f32',
        dims: [cfg.decPositions, cfg.dModel],
      });
    const caches = Array.from({ length: cfg.decLayers }, () => ({ k: cache(), v: cache() }));
    const biasOf = (ids: readonly number[]) => {
      const bias = new Float32Array(cfg.vocab);
      for (const id of ids) bias[id] = SUPPRESSED;
      return tensor(root, bias, { elems: cfg.vocab, dtype: 'f32', dims: [cfg.vocab] });
    };
    const suppress = biasOf(SUPPRESS_TOKENS);
    const suppressFirst = biasOf([...SUPPRESS_TOKENS, ...BEGIN_SUPPRESS_TOKENS]);
    return {
      model,
      half,
      runner,
      ex,
      caches,
      suppress,
      suppressFirst,
      dispose() {
        model.dispose();
        runner.dispose();
        for (const v of [suppress, suppressFirst, ...caches.flatMap((c) => [c.k, c.v])]) {
          v.buffer.destroy();
        }
        ex.dispose();
      },
    };
  } catch (err) {
    model.dispose();
    throw err;
  }
}

/** The teacher-forced run of a reference with the decoder prompt of each
 *  language in `prompts`: the encoder states of `samples` and every decode
 *  step past the prompt of `language`.
 *  The decoder takes the prompt before its last token, then `tokens`, which
 *  start at that token, one at a time through its cached step, and picks
 *  with nextTokenId under the suppression biases, as the transcriber does.
 *  The caches need no reset between clips: step t writes row t before
 *  attention reads rows 0 to t. */
const teacherForced =
  (prompts: Readonly<Record<string, readonly number[]>>) =>
  async (
    { model, half, ex, caches, suppress, suppressFirst }: Loaded,
    samples: Float32Array,
    tokens: Int32Array,
    language = 'en',
  ): Promise<Forced> => {
    const prompt = prompts[language];
    if (prompt === undefined) {
      throw new Error(`the reference has no prompt for ${language}`);
    }
    const head = prompt.slice(0, -1);
    if (tokens[0] !== prompt.at(-1)) {
      throw new Error(`a reference clip starts with token ${tokens[0]}, not the prompt's last`);
    }
    const root = defaultRoot();
    const { encoder, decoder } = model.model;
    /** Hands the buffer of an evaluated value back to the pool. */
    const release = (value: Value) => {
      ex.releaseOutput(value.buffer, value.shape);
      value.markReleased();
    };
    const read = async (value: Value) => {
      const data = await ex.readback(value.buffer, value.shape);
      release(value);
      return data;
    };

    const mel = tensor(root, logMel(samples), {
      elems: MEL_FRAMES * MEL_BINS,
      dtype: half ? 'f16' : 'f32',
      dims: [MEL_FRAMES, MEL_BINS],
    });
    const ids = tensor(root, Float32Array.from([...head, ...tokens]), [
      head.length + tokens.length,
      1,
    ]);
    try {
      const encoded = encoder.forward(mel);
      const cross = decoder.precomputeCross(encoded);
      evalValues([encoded, ...cross.flatMap((c) => [c.k, c.v])], ex);
      const states = await read(encoded);

      const logits: Float32Array[] = [];
      const picked: number[] = [];
      // The last token is the end of the text: nothing follows it.
      for (let t = 0; t < head.length + tokens.length - 1; t++) {
        const h = decoder.forward(decoder.embed(slice(ids, 0, t, t + 1), t), t, caches, cross);
        const first = t === head.length;
        const stepToken = decoder.nextTokenId(h, first ? suppressFirst : suppress);
        if (t < head.length) {
          // A prompt step only fills the caches.
          evalValues([stepToken], ex);
          release(stepToken);
          continue;
        }
        const stepLogits = matmul(decoder.embed_tokens.weight.value, transpose(h));
        evalValues([stepLogits, stepToken], ex);
        logits.push(await read(stepLogits));
        picked.push((await read(stepToken))[0]!);
      }
      for (const { k, v } of cross) {
        release(k);
        release(v);
      }
      return { states, logits, picked };
    } finally {
      mel.buffer.destroy();
      ids.buffer.destroy();
    }
  };

for (const manifest of [
  WHISPER_TINY_PARITY,
  WHISPER_TINY_INT8_PARITY,
  WHISPER_BASE_PARITY,
  WHISPER_BASE_INT8_PARITY,
  WHISPER_SMALL_PARITY,
  WHISPER_SMALL_INT8_PARITY,
]) {
  const tokens = await readJson<ReferenceTokens>(`${manifest.family}/inputs.json`);
  checkTokens(manifest.family, tokens);
  await runParity({
    manifest,
    load,
    // The reference is read for each model and let go after it: the six
    // together do not have to fit the page.
    measure: async (loaded, margins) => {
      const reference = await readReference(manifest.family);
      return measureSpeech(reference, teacherForced(tokens.prompts))(loaded, margins);
    },
    broken: {
      // The conv that reads the mel frames, a float tensor in either file:
      // everything after it, the text too, comes from its output.
      label: 'the first conv weight back to front',
      weights: (modelPath) => reversedWeights(modelPath, 'model.encoder.conv1.weight'),
    },
  });
}
