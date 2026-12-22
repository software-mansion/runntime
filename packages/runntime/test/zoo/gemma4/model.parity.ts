/** Gemma 4 E2B against its PyTorch reference on the same chats. Level A
 *  compares the hidden state after each prompt and of every step of the
 *  reference's answer, the model fed that answer a token at a time. Level B
 *  compares the token each of those steps picks, through the generator the
 *  runner decodes with, and the text createTextGenerator gives. An answer
 *  that leaves the reference's at a near-tie is reported and not gated. */
import tgpu from 'typegpu';
import { inject } from 'vitest';
import { defaultRoot, initRunntime, tensor, toArray } from '../../../src/core/internal.ts';
import { fromSafetensors } from '../../../src/core/weights/safetensors.ts';
import { requireTensor } from '../../../src/zoo/errors.ts';
import { GEMMA4_E2B } from '../../../src/zoo/gemma4/config.ts';
import {
  createGemma4Generator,
  tableRows,
  type Gemma4Generator,
  type Gemma4Tables,
} from '../../../src/zoo/gemma4/generator.ts';
import { Gemma4Model } from '../../../src/zoo/gemma4/model.ts';
import {
  createGemma4Tokenizer,
  formatGemma4Chat,
  type Gemma4Message,
} from '../../../src/zoo/gemma4/tokenizer.ts';
import { createTextGenerator, type TextGenerator } from '../../../src/zoo/index.ts';
import type { ModelPath } from '../../../src/zoo/load.ts';
import {
  readJson,
  readTensors,
  reversedWeights,
  rows,
  runParity,
  summaryCell,
  type Measured,
} from '../../parity/harness.ts';
import { cosine, summarize } from '../../parity/metrics.ts';
import { GEMMA4_E2B_PARITY } from './parity.manifest.ts';

// The head is one weight of 192 MiB: the device the model's docs page asks
// for, in place of gpu()'s default one.
initRunntime(
  await tgpu.init({
    device: {
      optionalFeatures: ['subgroups', 'shader-f16'],
      requiredLimits: { maxStorageBufferBindingSize: 2 ** 28 },
    },
  }),
);

const { family, settings } = GEMMA4_E2B_PARITY;
const cfg = GEMMA4_E2B;
const EMBED = 'model.language_model.embed_tokens.weight';
const PER_LAYER = 'model.language_model.embed_tokens_per_layer.weight';

/** The reference's tokenizer.json, in the references folder. */
const TOKENIZER = `${family}/weights/tokenizer.json`;

const { stopIds, chats } = await readJson<{
  stopIds: number[];
  chats: { messages: Gemma4Message[] }[];
}>(`${family}/inputs.json`);
/** The reference's answers, without the token that ends each. */
const { texts } = await readJson<{ texts: string[] }>(`${family}/outputs.json`);
const reference = await readTensors(`${family}/reference.safetensors`);
const idsOf = (i: number) => Array.from(reference.get(`${i}.ids`)!);

// What the runner builds a prompt and ends an answer with is the
// reference's: the ids of its chat template, and its stop ids.
const tokenizer = createGemma4Tokenizer(await readJson(TOKENIZER));
{
  const same = (got: readonly number[], want: readonly number[]) => got.join() === want.join();
  const sorted = (ids: readonly number[]) => [...ids].sort((a, b) => a - b);
  if (!same(sorted(tokenizer.stopIds), sorted(stopIds))) {
    throw new Error(`stop ids are ${tokenizer.stopIds.join()}, ${stopIds.join()} in the reference`);
  }
  chats.forEach(({ messages }, i) => {
    if (!same(tokenizer.encode(formatGemma4Chat(messages)), idsOf(i))) {
      throw new Error(`the prompt of chat ${i} is not the reference's`);
    }
  });
}

/** One set of weights loaded twice: the bare model and its generator for
 *  level A and the tokens, the public runner for the text. */
interface Loaded {
  model: Gemma4Model;
  tables: Gemma4Tables;
  generator: Gemma4Generator;
  runner: TextGenerator;
  dispose(): void;
}

async function load(
  config: (typeof GEMMA4_E2B_PARITY)['variants'][number]['config'],
  modelPath: ModelPath,
): Promise<Loaded> {
  const root = defaultRoot();
  const sd = await fromSafetensors(modelPath);
  const where = 'gemma4 checkpoint';
  const tables = {
    embed: await tableRows(requireTensor(sd, EMBED, where)),
    perLayer: await tableRows(requireTensor(sd, PER_LAYER, where), Math.sqrt(cfg.pleDim)),
  };
  const model = new Gemma4Model(cfg);
  if (config.dtype === 'f16') model.half(root);
  try {
    await model.loadStateDict(sd, { root });
    const generator = createGemma4Generator(model, tables, root);
    const runner = await createTextGenerator({
      ...config,
      modelPath,
      tokenizerPath: `/@fs${inject('parityDir')}/${TOKENIZER}`,
    }).catch((err: unknown) => {
      generator.dispose();
      throw err;
    });
    return {
      model,
      tables,
      generator,
      runner,
      dispose() {
        generator.dispose();
        runner.dispose();
        model.dispose();
      },
    };
  } catch (err) {
    model.dispose();
    throw err;
  }
}

/** The hidden state after the prompt `ids`, then after each token of
 *  `forced` added to it, on a context of their own. */
async function hiddenStates(
  { model, tables }: Loaded,
  ids: readonly number[],
  forced: readonly number[],
): Promise<Float32Array[]> {
  const root = defaultRoot();
  const { dtype } = model;
  const upload = (tokens: readonly number[], row: (id: number) => Float32Array, cols: number) => {
    const data = new Float32Array(tokens.length * cols);
    tokens.forEach((id, i) => data.set(row(id), i * cols));
    return tensor(root, data, { elems: data.length, dtype, dims: [tokens.length, cols] });
  };
  const context = model.createContext(root, ids.length + forced.length);
  const after = async (tokens: readonly number[]) => {
    const embed = upload(tokens, tables.embed, cfg.hidden);
    const ple = upload(tokens, tables.perLayer, cfg.layers * cfg.pleDim);
    try {
      return await toArray(model.forward({ embed, ple }, context));
    } finally {
      embed.buffer.destroy();
      ple.buffer.destroy();
    }
  };
  try {
    const states = [await after(ids)];
    for (const token of forced) states.push(await after([token]));
    return states;
  } finally {
    context.dispose();
  }
}

async function measure(
  loaded: Loaded,
  margins: Readonly<Record<string, number>>,
): Promise<Measured> {
  const { newTokens, topK } = settings;
  const promptDistances: number[] = [];
  const stepDistances: number[] = [];
  let firstWrong = 0;
  let stepsWrong = 0;
  let steps = 0;
  let nearTies = 0;
  let textsWrong = 0;
  let textsTied = 0;
  for (const [i, { messages }] of chats.entries()) {
    const ids = idsOf(i);
    // A row per token of the reference's answer, the one that ends it too.
    const count = reference.get(`${i}.topIds`)!.length / topK;
    const topIds = rows(reference.get(`${i}.topIds`)!, count);
    const topScores = rows(reference.get(`${i}.topScores`)!, count);
    const hidden = rows(reference.get(`${i}.hidden`)!, count);
    /** The tokens fed back: every one of the answer but its last. */
    const forced = topIds.slice(0, -1).map((top) => top[0]!);

    const states = await hiddenStates(loaded, ids, forced);
    states.forEach((state, step) => {
      (step === 0 ? promptDistances : stepDistances).push(1 - cosine(state, hidden[step]!));
    });

    /** Whether `token` is a miss at `step`: the reference scores its own
     *  token further above it than the margin, or does not hold it among
     *  its best. */
    const missed = (step: number, token: number): boolean => {
      const at = topIds[step]!.indexOf(token);
      if (at === 0) return false;
      const gap = at < 0 ? Infinity : topScores[step]![0]! - topScores[step]![at]!;
      if (gap <= margins.logitGap!) nearTies++;
      return gap > margins.logitGap!;
    };
    let token = await loaded.generator.start(ids, forced.length);
    if (missed(0, token)) firstWrong++;
    for (const [at, fed] of forced.entries()) {
      token = await loaded.generator.next(fed);
      if (missed(at + 1, token)) stepsWrong++;
    }
    steps += forced.length;

    const got = await loaded.runner.generate(messages, { maxNewTokens: newTokens });
    if (got !== texts[i]) {
      // Free running, a near-tie taken the other way changes the rest: the
      // answer still has to start with the reference's text before it.
      const tie = topScores.findIndex((scores) => scores[0]! - scores[1]! <= margins.logitGap!);
      const before = topIds.slice(0, Math.max(tie, 0)).map((top) => top[0]!);
      if (tie >= 0 && got.startsWith(tokenizer.decode(before))) textsTied++;
      else textsWrong++;
    }
  }
  const prompt = summarize(promptDistances);
  const step = summarize(stepDistances);
  return {
    cells: {
      'prompt hidden 1 − cos (mean / p99 / max)': summaryCell(prompt),
      'step hidden 1 − cos (mean / p99 / max)': summaryCell(step),
      'first tokens differing': `${firstWrong} of ${chats.length}`,
      'step tokens differing': `${stepsWrong} of ${steps}`,
      [`near-ties, not gated (of the reference's best ${topK})`]: `${nearTies}`,
      'answers differing': `${textsWrong} of ${chats.length}`,
      'answers differing after a near-tie, not gated': `${textsTied}`,
    },
    metrics: {
      hiddenCosineDistance: prompt.max,
      stepHiddenCosineDistance: step.max,
      firstTokenMismatches: firstWrong / chats.length,
      tokenMismatches: stepsWrong / steps,
      textMismatches: textsWrong / chats.length,
    },
  };
}

await runParity({
  manifest: GEMMA4_E2B_PARITY,
  load,
  measure,
  broken: {
    // No weight of the int4 file is a square float one.
    label: 'the last norm reversed',
    weights: (modelPath) => reversedWeights(modelPath, 'model.language_model.norm.weight'),
  },
});
