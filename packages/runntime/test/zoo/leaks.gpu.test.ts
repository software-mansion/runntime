/** GPU memory leak checks: each zoo model, built small with random weights,
 *  must free every GPU buffer it made on dispose, and must stop allocating
 *  once warm. The Privacy Filter, which takes any input length, must also hold
 *  the buffers of one length only. */
import type { TgpuRoot } from 'typegpu';
import { describe, expect, it } from 'vitest';
import { matrix, tensor3d, toArray } from '../../src/core/internal.ts';
import { tensor } from '../../src/core/gpu/buffers.ts';
import { gpuExecutor } from '../../src/core/gpu/eval.ts';
import { encodeAudio } from '../../src/zoo/embeddinggemma2/audioEncoder.ts';
import { EmbeddingGemma2AudioModel } from '../../src/zoo/embeddinggemma2/audioModel.ts';
import { createGemma4Generator } from '../../src/zoo/gemma4/generator.ts';
import { Gemma4Model } from '../../src/zoo/gemma4/model.ts';
import { REVERB } from '../../src/zoo/reverb/config.ts';
import { ReverbModel } from '../../src/zoo/reverb/model.ts';
import { createReverbSpeaker, type Voice } from '../../src/zoo/reverb/speaker.ts';
import { HIGGS_DECODER } from '../../src/zoo/higgs/config.ts';
import { HiggsDecoder } from '../../src/zoo/higgs/decoder.ts';
import { createHiggsEncodeCore } from '../../src/zoo/higgs/encodeCore.ts';
import { HiggsEncoder } from '../../src/zoo/higgs/encoder.ts';
import { MINILM_L6 } from '../../src/zoo/minilm/config.ts';
import { createMinilmEmbedCore } from '../../src/zoo/minilm/embedCore.ts';
import { MinilmModel } from '../../src/zoo/minilm/model.ts';
import { MobileNetV4Model } from '../../src/zoo/mobilenetv4/model.ts';
import { createLogitsRunner } from '../../src/zoo/privacy-filter/detector.ts';
import { VersorMT } from '../../src/zoo/versormt/model.ts';
import { createTranslator } from '../../src/zoo/versormt/translator.ts';
import { EagerModel as PrivacyFilterModel } from '../../src/zoo/privacy-filter/model.ts';
import { buffersSince, gpu, liveBuffers, randomF32, repeated, requireFeature } from '../gpu.ts';
import { AUDIO as TINY_EMBEDDINGGEMMA2_AUDIO } from './embeddinggemma2/towerCheckpoints.ts';
import { TINY as TINY_GEMMA4 } from './gemma4/tiny.ts';
import { CFG as HIGGS_ENCODER_CFG } from './higgs/encoderCheckpoint.ts';
import { loadRandomWeights } from './randomWeights.ts';

/** Calls a model makes before its buffer count must hold still: the first
 *  call per shape records replays and fills the pool. */
const WARM_CALLS = 3;
/** Calls after warm-up that must not allocate a single buffer. */
const STEADY_CALLS = 20;

/** A model as its runner holds it: one call, and the dispose that frees it. */
interface Runner {
  call(): Promise<unknown>;
  dispose(): void;
}

interface LeakCase {
  name: string;
  needs?: GPUFeatureName;
  build(root: TgpuRoot): Runner;
  /** Buffers a known leak, not fixed yet, leaves behind after dispose. */
  leftOnDispose?: string[];
  /** Buffers a known leak, not fixed yet, leaves behind on every warm call. */
  leftPerCall?: string[];
}

/** all-MiniLM-L6-v2 at two layers and a small vocab: the replay path for one
 *  text and the packed eager path for a batch. */
const TINY_MINILM = { ...MINILM_L6, layers: 2, vocab: 64 };

/** MobileNetV4 cut to one conv and one UIR block on a 32×32 input. */
const TINY_MNV4 = {
  stemOut: 8,
  stages: [
    [{ kind: 'cn', out: 16, kernelSize: 3, stride: 2 }],
    [{ kind: 'uir', out: 16, expand: 2, dwStartK: 3, dwMidK: 3, stride: 1 }],
  ],
  headHidden: 32,
  numClasses: 10,
  inputSize: 32,
} as const;

/** versorMT with one layer each side, width 16, a 64-token vocabulary and
 *  16 positions: enough steps for the beams to reorder. */
const TINY_VERSORMT = {
  languages: ['de', 'en'],
  vocabSize: 64,
  embeddingDim: 8,
  dModel: 16,
  heads: 2,
  encoderLayers: 1,
  encoderLoops: 2,
  encoderFf: 16,
  decoderLayers: 1,
  moe: { shared: 16, expert: 16, experts: 3 },
  emptyRows: [1],
  maxLength: 16,
  bos: 1,
  eos: 2,
  unk: 0,
  beam: 4,
  noRepeatNgram: 3,
  lengthPenaltyAlpha: 0.6,
};

/** The Higgs decoder with one upsampling block and 8 channels. */
const TINY_HIGGS = {
  ...HIGGS_DECODER,
  codebooks: 3,
  codebookSize: 5,
  codebookDim: 4,
  hidden: 8,
  latent: 8,
  channels: 8,
  strides: [2],
  kernel: 3,
};

/** Reverb with one layer of width 16 and two heads of 8. Codes stay
 *  1024 + the mask, as the sampler expects. */
const TINY_REVERB = {
  ...REVERB,
  layers: 1,
  hidden: 16,
  ffn: 16,
  heads: 2,
  kvHeads: 1,
  headDim: 8,
  vocab: 8,
  embeddingRank: 4,
};

/** The small Higgs encoder with a hop of 12 samples: 8 at 16 kHz, which
 *  HuBERT turns into one frame. Both branches give one frame per hop. */
const TINY_HIGGS_ENCODER = {
  ...HIGGS_ENCODER_CFG,
  acoustic: { ...HIGGS_ENCODER_CFG.acoustic, strides: [3, 4] },
};

/** The Privacy Filter with one block and four experts, called with `length`
 *  tokens. The width stays 640, the network has it fixed. */
function tinyPrivacyFilter(root: TgpuRoot) {
  const model = new PrivacyFilterModel({ blocks: 1, experts: 4, vocab: 64, logits: 33 });
  loadRandomWeights(model, root);
  const runner = createLogitsRunner(model);
  return {
    call: (length = 5) => runner.logits(Array.from({ length }, (_, i) => i + 1)),
    dispose: () => runner.dispose(),
  };
}

/** The codec decoder Reverb's codes need: 8 codebooks of 1024. */
const REVERB_CODEC = { ...TINY_HIGGS, codebooks: 8, codebookSize: 1024 };

/** The uploads one MiniLM batch call of 5 tokens never frees, in the order
 *  they are made: the [5, 2] segments from MinilmModel.forward, the [2, 5]
 *  selector from embedPooledBatch, and the id and position lists gatherRows
 *  uploads for Embedding.forward. */
const MINILM_BATCH_UPLOADS = [
  ...['40 B, usage 140', '40 B, usage 140'],
  ...['20 B, usage 140', '20 B, usage 140'],
];
/** The [2, 384] embeddings toArray keeps out of the pool. */
const MINILM_BATCH_RESULT = '3072 B, usage 140';

const CASES: LeakCase[] = [
  {
    name: 'MiniLM, one text',
    // Without subgroups attention takes the rows route, which leaves other
    // buffers.
    needs: 'subgroups',
    build(root) {
      const model = new MinilmModel(TINY_MINILM);
      loadRandomWeights(model, root);
      const core = createMinilmEmbedCore(model);
      return {
        call: () => core.embedPooled([1, 2, 3, 4, 5]),
        dispose: () => {
          core.dispose();
          model.dispose();
        },
      };
    },
  },
  {
    name: 'MiniLM, a batch',
    // Without subgroups attention takes the rows route, which leaves other
    // buffers.
    needs: 'subgroups',
    build(root) {
      const model = new MinilmModel(TINY_MINILM);
      loadRandomWeights(model, root);
      const core = createMinilmEmbedCore(model);
      return {
        call: () =>
          core.embedPooledBatch([
            [1, 2, 3],
            [4, 5],
          ]),
        dispose: () => {
          core.dispose();
          model.dispose();
        },
      };
    },
    leftOnDispose: [...MINILM_BATCH_UPLOADS, MINILM_BATCH_RESULT],
    leftPerCall: [...MINILM_BATCH_UPLOADS, MINILM_BATCH_RESULT],
  },
  {
    name: 'MobileNetV4',
    needs: 'shader-f16',
    build(root) {
      const model = new MobileNetV4Model(TINY_MNV4, { root });
      loadRandomWeights(model, root);
      const ex = gpuExecutor(root);
      const size = TINY_MNV4.inputSize;
      const input = tensor(root, randomF32(3 * size * size), tensor3d(3, size, size));
      return {
        call: () => toArray(model.forward(input), ex),
        dispose: () => {
          model.dispose();
          ex.dispose();
          input.buffer.destroy();
        },
      };
    },
    // toArray keeps its 10-class result out of the pool.
    leftPerCall: ['40 B, usage 140'],
  },
  {
    name: 'Higgs decoder',
    build(root) {
      const model = new HiggsDecoder(TINY_HIGGS);
      loadRandomWeights(model, root);
      const ex = gpuExecutor(root);
      const frames = 4;
      const codes = new Int32Array(TINY_HIGGS.codebooks * frames).fill(1);
      const ids = model.ids(codes, frames).map((rows) => tensor(root, rows, matrix(frames, 1)));
      return {
        call: () => toArray(model.forward(ids), ex),
        dispose: () => {
          model.dispose();
          ex.dispose();
          for (const id of ids) id.buffer.destroy();
        },
      };
    },
    // toArray keeps its 8-sample result out of the pool.
    leftPerCall: ['32 B, usage 140'],
  },
  {
    name: 'Higgs encoder',
    build(root) {
      const encoder = new HiggsEncoder(TINY_HIGGS_ENCODER);
      loadRandomWeights(encoder, root);
      const core = createHiggsEncodeCore(root, encoder);
      const samples = randomF32(4 * encoder.hop);
      return { call: () => core.encode(samples), dispose: () => core.dispose() };
    },
  },
  {
    name: 'Reverb',
    build(root) {
      const model = new ReverbModel(TINY_REVERB);
      const codec = new HiggsDecoder(REVERB_CODEC);
      loadRandomWeights(model, root);
      loadRandomWeights(codec, root);
      const speaker = createReverbSpeaker(root, model, codec, { encode: () => [1, 2, 3] });
      const frames = 4;
      const voice: Voice = {
        codes: new Int32Array(TINY_REVERB.codebooks * frames).fill(1),
        frames,
        transcript: 'abcd',
        language: 'en',
      };
      return {
        call: async () => {
          const { tokens, frames } = await speaker.generate('ab', voice, { steps: 2 });
          return speaker.decode(tokens, frames);
        },
        dispose: () => speaker.dispose(),
      };
    },
  },
  {
    // The first call uploads the distance bias rows and frees relative_k_proj,
    // dispose() frees the rows and is a no-op for relative_k_proj.
    name: 'EmbeddingGemma 2 audio tower',
    build(root) {
      const model = new EmbeddingGemma2AudioModel(TINY_EMBEDDINGGEMMA2_AUDIO);
      loadRandomWeights(model, root);
      const ex = gpuExecutor(root);
      // 7 frames: 161 samples for the first, 160 for each one after.
      const clip = randomF32(161 + 6 * 160);
      return {
        call: () => encodeAudio(model, clip, ex),
        dispose: () => {
          model.dispose();
          ex.dispose();
        },
      };
    },
    // toArray keeps its [2, 512] tokens out of the pool.
    leftPerCall: ['4096 B, usage 140'],
  },
  { name: 'Privacy Filter', build: tinyPrivacyFilter },
  {
    name: 'versorMT',
    build(root) {
      const model = new VersorMT(TINY_VERSORMT);
      loadRandomWeights(model, root);
      const translator = createTranslator(model, root);
      return {
        call: () => translator.translate([5, 6, 7], 'de', 'en'),
        dispose: () => {
          translator.dispose();
          model.dispose();
        },
      };
    },
  },
  {
    // A prompt longer than the sliding window, then two steps on the context
    // the generator keeps between calls.
    name: 'Gemma 4',
    build(root) {
      const model = new Gemma4Model(TINY_GEMMA4);
      loadRandomWeights(model, root);
      const { hidden, layers, pleDim } = TINY_GEMMA4;
      const tables = {
        embed: (id: number) => randomF32(hidden, id + 1),
        perLayer: (id: number) => randomF32(layers * pleDim, id + 1),
      };
      const generator = createGemma4Generator(model, tables, root);
      return {
        async call() {
          const first = await generator.start([2, 5, 9, 8, 7, 6, 5, 4, 3, 2, 1, 10], 2);
          return generator.next(await generator.next(first));
        },
        dispose: () => {
          generator.dispose();
          model.dispose();
        },
      };
    },
  },
];

describe.for(CASES)('$name', ({ build, needs, leftOnDispose = [], leftPerCall = [] }) => {
  it('frees every buffer on dispose', async (ctx) => {
    const { root } = await gpu();
    if (needs) requireFeature(ctx, root, needs);
    // A throwaway run first: pipelines and the readback staging buffer belong
    // to the root and outlive every model.
    const first = build(root);
    await first.call();
    first.dispose();

    const before = liveBuffers();
    const runner = build(root);
    await runner.call();
    runner.dispose();
    expect(buffersSince(before)).toEqual(leftOnDispose);
  });

  it('stops allocating once warm', async (ctx) => {
    const { root } = await gpu();
    if (needs) requireFeature(ctx, root, needs);
    const runner = build(root);
    try {
      for (let i = 0; i < WARM_CALLS; i++) await runner.call();
      const before = liveBuffers();
      for (let i = 0; i < STEADY_CALLS; i++) await runner.call();
      expect(buffersSince(before)).toEqual(repeated(leftPerCall, STEADY_CALLS));
    } finally {
      runner.dispose();
    }
  });
});

it('Privacy Filter keeps the buffers of the last length only', async () => {
  const { root } = await gpu();
  // By size: every call swaps its uploads for ones like them.
  const liveSizes = () => [...liveBuffers()].map((b) => b.size).sort((x, y) => x - y);
  // A throwaway run of every length first: the device keeps the dims
  // uniforms of each for good.
  const throwaway = tinyPrivacyFilter(root);
  for (const length of [5, 9, 17]) await throwaway.call(length);
  throwaway.dispose();

  const runner = tinyPrivacyFilter(root);
  try {
    for (let i = 0; i < WARM_CALLS; i++) await runner.call(5);
    const oneLength = liveSizes();
    for (const length of [9, 17, 5]) await runner.call(length);
    expect(liveSizes()).toEqual(oneLength);
  } finally {
    runner.dispose();
  }
});

it('Gemma 4 keeps the buffers of the last prompt length and one context', async () => {
  const { root } = await gpu();
  const build = () => {
    const model = new Gemma4Model(TINY_GEMMA4);
    loadRandomWeights(model, root);
    const { hidden, layers, pleDim } = TINY_GEMMA4;
    const generator = createGemma4Generator(
      model,
      {
        embed: (id) => randomF32(hidden, id + 1),
        perLayer: (id) => randomF32(layers * pleDim, id + 1),
      },
      root,
    );
    return {
      /** A prompt of `length` tokens and two steps, as the runner makes them. */
      async call(length: number) {
        const ids = Array.from({ length }, (_, i) => i + 2);
        await generator.next(await generator.next(await generator.start(ids, 2)));
        generator.trim();
      },
      dispose() {
        generator.dispose();
        model.dispose();
      },
    };
  };
  // Without the dims uniforms: every position has its own.
  const liveSizes = () =>
    [...liveBuffers()]
      .filter((b) => (b.usage & GPUBufferUsage.UNIFORM) === 0)
      .map((b) => b.size)
      .sort((x, y) => x - y);
  const leftSince = (before: ReadonlySet<GPUBuffer>) =>
    [...liveBuffers()].filter((b) => !before.has(b) && (b.usage & GPUBufferUsage.UNIFORM) === 0);
  // A throwaway run first: pipelines and the readback staging buffer belong
  // to the root.
  const throwaway = build();
  await throwaway.call(30);
  throwaway.dispose();

  const before = liveBuffers();
  const runner = build();
  // The longer prompt makes a context of its own size, which the shorter
  // ones after it keep.
  for (const length of [12, 30, 12, 12]) await runner.call(length);
  const oneLength = liveSizes();
  for (const length of [20, 30, 12, 12]) await runner.call(length);
  expect(liveSizes()).toEqual(oneLength);
  runner.dispose();
  expect(leftSince(before)).toEqual([]);
});

it('versorMT frees a failed translation', async () => {
  const { root } = await gpu();
  // A throwaway run first, as above.
  const first = new VersorMT(TINY_VERSORMT);
  loadRandomWeights(first, root);
  const warm = createTranslator(first, root);
  await warm.translate([5, 6, 7], 'de', 'en');
  warm.dispose();
  first.dispose();

  const before = liveBuffers();
  const model = new VersorMT(TINY_VERSORMT);
  loadRandomWeights(model, root);
  const translator = createTranslator(model, root);
  // The third step throws after its embeddings are uploaded and the caches
  // reordered.
  const stepLogits = model.stepLogits.bind(model);
  model.stepLogits = (...args) => {
    if (args[6] === 2) throw new Error('step failed');
    return stepLogits(...args);
  };
  await expect(translator.translate([5, 6, 7], 'de', 'en')).rejects.toThrow('step failed');
  translator.dispose();
  model.dispose();
  expect(buffersSince(before)).toEqual([]);
});
