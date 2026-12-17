/** versorMT-EU10 against its PyTorch reference on FLORES-200 sentences.
 *  Level A compares, for the first sentences, the encoder output and the
 *  logits of every decoder step, every beam fed the reference's own
 *  translation one token at a time through the cached step the translator
 *  decodes with. Level B compares the token each step ranks first, and the
 *  translator's beam-search output: the ids, and chrF against the
 *  reference's translations. */
import { Tokenizer } from '@huggingface/tokenizers';
import { inject } from 'vitest';
import {
  defaultRoot,
  evalValues,
  gpuExecutor,
  slice,
  tensor,
  toArray,
  type Value,
} from '../../../src/core/index.ts';
import { fromSafetensors } from '../../../src/core/weights/safetensors.ts';
import type { ModelPath } from '../../../src/zoo/load.ts';
import { ropeTables } from '../../../src/zoo/shared/rope.ts';
import { parseConfig } from '../../../src/zoo/versormt/config.ts';
import { ROPE_THETA, VersorMT, type SelfKV } from '../../../src/zoo/versormt/model.ts';
import { createTranslator, type Translator } from '../../../src/zoo/versormt/translator.ts';
import { gpu } from '../../gpu.ts';
import {
  readJson,
  readTensors,
  rows,
  runParity,
  summaryCell,
  transposedWeights,
  type Measured,
} from '../../parity/harness.ts';
import { chrf, cosine, maxAbsError, rankMismatches, summarize } from '../../parity/metrics.ts';
import { VERSORMT_PARITY } from './parity.manifest.ts';

await gpu();

const { family } = VERSORMT_PARITY;
/** A hosted file as is, a file of the references folder as the dev server
 *  serves it. */
const urlOf = (path: string) =>
  path.startsWith('https://') ? path : `/@fs${inject('parityDir')}/${path}`;

interface Sentence {
  src: string;
  tgt: string;
}
const { sentences } = await readJson<{ sentences: Sentence[] }>(`${family}/inputs.json`);
const { translations: referenceTexts } = await readJson<{ translations: string[] }>(
  `${family}/outputs.json`,
);
const reference = await readTensors(`${family}/reference.safetensors`);
const cfg = parseConfig(await readJson(`${family}/weights/config.json`));
const tokenizer = new Tokenizer(await readJson(`${family}/weights/tokenizer.json`), {});
const { teacherForced } = VERSORMT_PARITY.settings;
const ids = (name: string) => Array.from(reference.get(name)!);

/** One set of weights: the bare model for level A, the translator for the
 *  beam search, and the decoder caches level A steps through. */
interface Loaded {
  model: VersorMT;
  translator: Translator;
  dispose(): void;
}

async function load(
  config: (typeof VERSORMT_PARITY)['variants'][number]['config'],
  modelPath: ModelPath,
): Promise<Loaded> {
  const root = defaultRoot();
  const model = new VersorMT(cfg);
  if (config.dtype === 'f16') model.half(root);
  try {
    const source = typeof modelPath === 'string' ? urlOf(modelPath) : modelPath;
    await model.loadStateDict(await fromSafetensors(source), { root });
    await model.buildOutputTable(root);
  } catch (err) {
    model.dispose();
    throw err;
  }
  const translator = createTranslator(model, root);
  return {
    model,
    translator,
    dispose() {
      translator.dispose();
      model.dispose();
    },
  };
}

/** The encoder output of sentence i and the logits of every decoder step,
 *  [<s>, ...the reference translation] fed to every beam. The beams all
 *  hold the same tokens, so their rows agree and the first one is read. */
async function teacherForcedSteps(model: VersorMT, i: number) {
  const root = defaultRoot();
  const ex = gpuExecutor(root);
  const { beam, dModel, heads, embeddingDim, bos } = cfg;
  const headDim = dModel / heads;
  const dtype = model.bos.shape.dtype === 'f16' ? 'f16' : 'f32';
  const act = (data: Float32Array, dims: [number, number]) =>
    tensor(root, data, { elems: data.length, dtype, dims });
  const { src, tgt } = sentences[i]!;
  const source = ids(`source.${i}`);
  const tokens = [bos, ...ids(`translation.${i}`)];
  const positions = Math.max(source.length, tokens.length);
  const rope = ropeTables(positions, headDim, ROPE_THETA);
  // Each position's rope row once per beam, as the translator lays them out.
  const perBeam = (table: Float32Array) => {
    const out = new Float32Array(positions * beam * headDim);
    for (let t = 0; t < positions; t++) {
      for (let b = 0; b < beam; b++) {
        out.set(table.subarray(t * headDim, (t + 1) * headDim), (t * beam + b) * headDim);
      }
    }
    return out;
  };
  const owned: Value[] = [
    tensor(root, rope.cos, [positions, headDim]),
    tensor(root, rope.sin, [positions, headDim]),
    tensor(root, perBeam(rope.cos), [positions * beam, headDim]),
    tensor(root, perBeam(rope.sin), [positions * beam, headDim]),
  ];
  const [encCos, encSin, decCos, decSin] = owned as [Value, Value, Value, Value];
  const empty = new Float32Array(tokens.length * beam * dModel);
  const caches: SelfKV[] = model.decoder.items.map(() => {
    const kv = {
      k: act(empty, [tokens.length, beam * dModel]),
      v: act(empty, [tokens.length, beam * dModel]),
    };
    owned.push(kv.k, kv.v);
    return kv;
  });
  try {
    const n = source.length;
    const emb = act(model.embed(source), [n, embeddingDim]);
    owned.push(emb);
    const x = cfg.languages.indexOf(src);
    const y = cfg.languages.indexOf(tgt);
    const memory = model.encode(emb, x, y, slice(encCos, 0, 0, n), slice(encSin, 0, 0, n));
    const cross = model.crossKV(memory, y);
    evalValues([memory, ...cross.flatMap((c) => [c.k, c.v])], ex);
    const states = await ex.readback(memory.buffer, memory.shape);
    const logits: Float32Array[] = [];
    for (const [t, token] of tokens.entries()) {
      const stepEmb = act(model.embed(Array(beam).fill(token)), [beam, embeddingDim]);
      const bosRows = token === bos ? act(new Float32Array(beam).fill(1), [beam, 1]) : undefined;
      const step = model.stepLogits(
        stepEmb,
        bosRows,
        slice(decCos, 0, t * beam, (t + 1) * beam),
        slice(decSin, 0, t * beam, (t + 1) * beam),
        caches,
        cross,
        t,
      );
      logits.push((await toArray(step, ex)).slice(0, cfg.vocabSize));
      ex.releaseValues([step]);
      stepEmb.buffer.destroy();
      bosRows?.buffer.destroy();
    }
    return { states, logits };
  } finally {
    for (const v of owned) v.buffer.destroy();
    ex.dispose();
  }
}

async function measure(
  { model, translator }: Loaded,
  margins: Readonly<Record<string, number>>,
): Promise<Measured> {
  const encoderCosine: number[] = [];
  const encoderError: number[] = [];
  const logitsCosine: number[] = [];
  const logitsError: number[] = [];
  let steps = 0;
  let mismatches = 0;
  let nearTies = 0;
  const margin = margins.logitGap;
  for (let i = 0; i < teacherForced; i++) {
    const { states, logits } = await teacherForcedSteps(model, i);
    const want = reference.get(`encoder.${i}`)!;
    encoderCosine.push(1 - cosine(states, want));
    encoderError.push(maxAbsError(states, want));
    const wantLogits = rows(reference.get(`logits.${i}`)!, logits.length);
    logits.forEach((got, t) => {
      const wantStep = wantLogits[t]!;
      logitsCosine.push(1 - cosine(got, wantStep));
      logitsError.push(maxAbsError(got, wantStep));
      const pick = [argmax(got)];
      const top = [argmax(wantStep)];
      // Without a margin any differing token is a mismatch.
      const { count, nearTies: near } =
        margin === undefined
          ? { count: Number(pick[0] !== top[0]), nearTies: 0 }
          : rankMismatches(pick, top, wantStep, margin);
      mismatches += count;
      nearTies += near;
    });
    steps += logits.length;
  }

  // Level B: the translator's beam search on every sentence.
  const texts: string[] = [];
  let differing = 0;
  for (const [i, s] of sentences.entries()) {
    const out = await translator.translate(ids(`source.${i}`), s.src, s.tgt);
    if (out.ids.join(' ') !== ids(`translation.${i}`).join(' ')) differing++;
    texts.push(tokenizer.decode(out.ids, { skip_special_tokens: true }));
  }
  const gotChrf = chrf(texts, referenceTexts);

  const encoderCosineDistance = summarize(encoderCosine);
  const encoderErrors = summarize(encoderError);
  const logitsCosineDistance = summarize(logitsCosine);
  const logitsErrors = summarize(logitsError);
  return {
    cells: {
      'encoder: 1 − cos (mean / p99 / max)': summaryCell(encoderCosineDistance),
      'encoder: max error (mean / p99 / max)': summaryCell(encoderErrors),
      'logits: 1 − cos (mean / p99 / max)': summaryCell(logitsCosineDistance),
      'logits: max error (mean / p99 / max)': summaryCell(logitsErrors),
      'top tokens differing': `${((100 * mismatches) / steps).toFixed(2)}%`,
      'near-ties, not gated': margin === undefined ? '—' : `${nearTies}`,
      'translations differing': `${differing} / ${sentences.length}`,
      'chrF against the reference': gotChrf.toFixed(2),
    },
    metrics: {
      encoderCosineDistance: encoderCosineDistance.max,
      encoderError: encoderErrors.max,
      logitsCosineDistance: logitsCosineDistance.max,
      logitsError: logitsErrors.max,
      tokenMismatches: mismatches / steps,
      translationMismatches: differing / sentences.length,
      chrfDistance: 100 - gotChrf,
    },
  };
}

function argmax(xs: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < xs.length; i++) if (xs[i]! > xs[best]!) best = i;
  return best;
}

await runParity({
  manifest: VERSORMT_PARITY,
  load,
  measure,
  broken: {
    // An encoder weight: the decoder reads the encoder output, so it shapes
    // the logits and the translations too.
    label: 'one encoder weight transposed',
    weights: (modelPath) =>
      transposedWeights(urlOf(modelPath), 'encoder.0.self_attn.out_proj.weight'),
  },
});
