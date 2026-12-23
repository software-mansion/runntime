/** The graph Gemma 4 builds for a prompt and for a step, on stand-in weights
 *  with no GPU, and how it loads its checkpoint: E2B's real head sizes pass
 *  every op's checks, and the tiny model shows what each layer attends. */
import { describe, expect, it, vi } from 'vitest';
import { pending } from '../../../src/core/graph/value.ts';
import { WINDOW_INF } from '../../../src/core/graph/ops/shared.ts';
import { bufferSource, fromSafetensors } from '../../../src/core/weights/safetensors.ts';
import {
  firstSharedLayer,
  GEMMA4_E2B,
  kvSource,
  type Gemma4Config,
} from '../../../src/zoo/gemma4/config.ts';
import { Gemma4Model, type Gemma4Context } from '../../../src/zoo/gemma4/model.ts';
import { input, materializedInput } from '../../core/graph/values.ts';
import { attentionScales, standInWeights } from '../attentionScales.ts';
import { chunksFetched, onceInFileOrder, zeroCheckpoint } from '../chunkedLoad.ts';
import { opNodes } from '../graphNodes.ts';
import { ropeLayouts } from '../ropeLayouts.ts';
import { stackedParts } from '../stackedParts.ts';
import { TINY } from './tiny.ts';

const POSITIONS = 16;

/** A context of `cfg` on stub buffers. */
function context(cfg: Gemma4Config): Gemma4Context {
  const { sliding, full } = cfg.attention;
  const table = (headDim: number) => materializedInput([POSITIONS, headDim]);
  const ropeOf = (headDim: number) => ({ cos: table(headDim), sin: table(headDim) });
  return {
    positions: POSITIONS,
    length: 0,
    rope: { sliding: ropeOf(sliding.headDim), full: ropeOf(full.headDim) },
    caches: cfg.layerTypes.slice(0, firstSharedLayer(cfg)).map((type) => ({
      k: table(cfg.attention[type].headDim),
      v: table(cfg.attention[type].headDim),
    })),
    dispose() {},
  };
}

const rows = (cfg: Gemma4Config, n: number) => ({
  embed: input([n, cfg.hidden]),
  ple: input([n, cfg.layers * cfg.pleDim]),
});

describe('Gemma4Model', () => {
  const cfg = GEMMA4_E2B;
  const model = standInWeights(new Gemma4Model(cfg));

  // The shared layers and every layer of a step run one query row on heads
  // of 256 and 512.
  it.each([
    ['a prompt of 4 rows, then a step', [4, 1]],
    ['a prompt of 2 rows', [2]],
  ])('gives the hidden state of the last row for %s', (_, forwards) => {
    const held = context(cfg);
    let length = 0;
    for (const n of forwards) {
      const hidden = model.forward(rows(cfg, n), held);
      length += n;
      expect(hidden.shape.dims).toEqual([1, cfg.hidden]);
      expect(held.length).toBe(length);
      // q and k are RMS-normed per head, so no score is scaled.
      expect(new Set(attentionScales(hidden))).toEqual(new Set([1]));
      expect(model.nextToken(hidden).shape.dims).toEqual([1, 1]);
    }
  });
});

describe('Gemma4Model checkpoint', () => {
  /** A zero checkpoint the model loads. */
  const file = () => zeroCheckpoint(new Gemma4Model(TINY), [], {});

  // Each layer with its own keys and values stacks q_proj, k_proj and
  // v_proj, which must bind where the file holds them, or the loader fetches
  // an evicted chunk again. The file holds o_proj and q_proj between k_proj
  // and v_proj: 80 KB in the full layer, within the 4 chunks the source
  // keeps.
  it('fetches each chunk of its checkpoint once, in file order', async () => {
    const chunks = await chunksFetched(new Gemma4Model(TINY), file(), 32768);
    expect(chunks.length).toBeGreaterThan(12);
    expect(chunks).toEqual(onceInFileOrder(chunks));
  });

  it('stacks q, k and v in that order, in the layers with their own', async () => {
    const own = Array.from({ length: firstSharedLayer(TINY) }, (_, i) => [
      `model.language_model.layers.${i}.self_attn.qkv`,
      ['q_proj', 'k_proj', 'v_proj'],
    ]);
    expect(await stackedParts(new Gemma4Model(TINY), file())).toEqual(Object.fromEntries(own));
  });

  // google/gemma-4-E2B-it holds k_proj, v_proj and k_norm for the shared
  // layers too, and the per-layer table.
  it('loads a checkpoint with keys and values for the shared layers strict, without a warning', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const lm = 'model.language_model';
    const extra: Record<string, number[]> = {
      [`${lm}.embed_tokens_per_layer.weight`]: [TINY.vocab, TINY.layers * TINY.pleDim],
    };
    for (let i = firstSharedLayer(TINY); i < TINY.layers; i++) {
      const { headDim } = TINY.attention[TINY.layerTypes[i]!];
      const at = `${lm}.layers.${i}.self_attn`;
      extra[`${at}.k_proj.weight`] = [headDim, TINY.hidden];
      extra[`${at}.v_proj.weight`] = [headDim, TINY.hidden];
      extra[`${at}.k_norm.weight`] = [headDim];
    }
    const model = new Gemma4Model(TINY);
    const sd = await fromSafetensors(bufferSource(zeroCheckpoint(model, [], extra)));
    await model.loadStateDict(sd, {
      upload: (_data, shape) => pending(shape, 'reshape', []),
      strict: true,
    });
    expect(warn).not.toHaveBeenCalled();
    warn.mockRestore();
  });
});

describe('Gemma4Model attention', () => {
  /** Where the attrs of an attn node hold the left window and the position
   *  of its first query row. */
  const WINDOW_LEFT = 3;
  const Q_POS_OFFSET = 5;
  const PROMPT = 4;
  const forward = () => {
    const model = standInWeights(new Gemma4Model(TINY));
    const held = context(TINY);
    const prompt = model.forward(rows(TINY, PROMPT), held);
    return { held, prompt, step: model.forward(rows(TINY, 1), held) };
  };
  /** The attn nodes under `hidden` whose heads are those of `type`. */
  const nodesOf = (hidden: ReturnType<typeof forward>['prompt'], type: 'sliding' | 'full') =>
    opNodes('attn', hidden).filter((n) => n.attrs![2] === TINY.attention[type].headDim);
  const layersOf = (type: 'sliding' | 'full') => TINY.layerTypes.filter((t) => t === type).length;

  // A sliding layer sees its window, the query's own row counted in; a full
  // layer every row before it.
  it.each([
    ['sliding', TINY.slidingWindow - 1],
    ['full', WINDOW_INF],
  ] as const)('gives every %s layer its window', (type, window) => {
    const { prompt, step } = forward();
    for (const hidden of [prompt, step]) {
      const windows = nodesOf(hidden, type).map((n) => n.attrs![WINDOW_LEFT]);
      expect(windows).toEqual(Array(layersOf(type)).fill(window));
    }
  });

  // A layer with its own keys and values attends from every new row. The
  // last of them and every shared one attend from the last row alone.
  it('puts each query at its position in the context', () => {
    const { prompt, step } = forward();
    const offsets = (hidden: typeof prompt) =>
      opNodes('attn', hidden)
        .map((n) => n.attrs![Q_POS_OFFSET])
        .sort();
    const shared = TINY.kvSharedLayers;
    expect(offsets(prompt)).toEqual([
      ...Array(TINY.layers - shared - 1).fill(0),
      ...Array(shared + 1).fill(PROMPT - 1),
    ]);
    expect(offsets(step)).toEqual(Array(TINY.layers).fill(PROMPT));
  });

  it('has the shared layers read the keys and values of the last layer of their kind', () => {
    const { held, prompt } = forward();
    for (const type of ['sliding', 'full'] as const) {
      const cache = held.caches[kvSource(TINY, type)]!;
      // Each reads the rows written into that layer's cache.
      const reading = nodesOf(prompt, type).filter(
        (n) =>
          n.inputs[1]!.pending?.inputs[0] === cache.k &&
          n.inputs[2]!.pending?.inputs[0] === cache.v,
      );
      const shared = TINY.layerTypes.slice(firstSharedLayer(TINY)).filter((t) => t === type);
      expect(reading).toHaveLength(1 + shared.length);
    }
  });

  // HF's rotate_half splits a head in half: pairs (p, p + headDim/2). q and
  // k of each layer with its own keys, q of each shared one.
  it('ropes in the half layout', () => {
    const own = TINY.layers - TINY.kvSharedLayers;
    expect(ropeLayouts(forward().prompt)).toEqual(
      Array(2 * own + TINY.kvSharedLayers).fill({ layout: 'half', ropesPerHead: 1 }),
    );
  });
});
