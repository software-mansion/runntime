/** GPU memory leak checks: each zoo model, built small with random weights,
 *  must free every GPU buffer it made on dispose, and must stop allocating
 *  once warm. A model that takes any input length must also hold the buffers
 *  of one length only. */
import type { TgpuRoot } from 'typegpu';
import { describe, expect, it, onTestFinished, vi } from 'vitest';
import { matrix, tensor3d, toArray } from '../../src/core/index.ts';
import { tensor } from '../../src/core/gpu/buffers.ts';
import { gpuExecutor } from '../../src/core/gpu/eval.ts';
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
import { EagerModel as PrivacyFilterModel } from '../../src/zoo/privacy-filter/model.ts';
import {
  buffersSince,
  gpu,
  liveBuffers,
  liveBufferSizes,
  randomF32,
  repeated,
  requireFeature,
} from '../gpu.ts';
import { CFG as HIGGS_ENCODER_CFG } from './higgs/encoderCheckpoint.ts';
import { loadRandomWeights } from './randomWeights.ts';

/** Calls a model makes before its buffer count must hold still: the first
 *  call per shape records replays and fills the pool. */
const WARM_CALLS = 3;
/** Calls after warm-up that must not allocate a single buffer. */
const STEADY_CALLS = 20;

/** A model as its runner holds it: one call, and the dispose that frees it. */
interface Runner {
  /** `length` is the input length, for a model that takes any. */
  call(length?: number): Promise<unknown>;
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
  /** Input lengths to run in turn, for a model that takes any. */
  lengths?: number[];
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

/** The Higgs decoder with one upsampling block and 8 channels. */
const TINY_HIGGS = {
  ...HIGGS_DECODER,
  codebooks: 3,
  codebookSize: 5,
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

/** The Privacy Filter with one block and four experts. The width stays 640,
 *  the network has it fixed. */
const TINY_PRIVACY_FILTER = {
  blocks: 1,
  experts: 4,
  vocab: 64,
  logits: 33,
  weightFormat: 'f32',
} as const;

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
      const input = tensor(root, model.latents(codes, frames), matrix(frames, TINY_HIGGS.latent));
      return {
        call: () => toArray(model.forward(input), ex),
        dispose: () => {
          model.dispose();
          ex.dispose();
          input.buffer.destroy();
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
    name: 'Privacy Filter',
    build(root) {
      const model = new PrivacyFilterModel(TINY_PRIVACY_FILTER);
      loadRandomWeights(model, root);
      const runner = createLogitsRunner(model);
      return {
        // Ids stay under the vocab of 64 at any length.
        call: (length = 5) => runner.logits(Array.from({ length }, (_, i) => (i % 63) + 1)),
        dispose: () => runner.dispose(),
      };
    },
    lengths: [5, 9, 17],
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

const VARIABLE_LENGTH_CASES = CASES.filter((c) => c.lengths !== undefined);

describe.for(VARIABLE_LENGTH_CASES)('$name', ({ build, needs, lengths = [] }) => {
  it('keeps the buffers of the last length only', async (ctx) => {
    const { root } = await gpu();
    if (needs) requireFeature(ctx, root, needs);
    const [first, ...others] = lengths;
    // A throwaway run of every length first: the device keeps the dims
    // uniforms of each for good.
    const throwaway = build(root);
    for (const length of lengths) await throwaway.call(length);
    throwaway.dispose();

    const runner = build(root);
    try {
      for (let i = 0; i < WARM_CALLS; i++) await runner.call(first);
      const oneLength = liveBufferSizes();
      for (const length of [...others, first]) await runner.call(length);
      expect(liveBufferSizes()).toEqual(oneLength);
    } finally {
      runner.dispose();
    }
  });
});

/** Tokens of the call that goes over SMALL_BINDING_LIMIT partway. */
const OVER_LIMIT_TOKENS = 65;
/** A maxStorageBufferBindingSize, in bytes, between two buffers of a call of
 *  OVER_LIMIT_TOKENS: the [65, 640] f32 upload is 166400 B and fits, the
 *  [65, 1152] f32 query, key and value rows are 299520 B and do not. */
const SMALL_BINDING_LIMIT = 200_000;

const injected = (): never => {
  throw new Error('injected');
};

/** Makes the `nth` createBuffer from now on throw, counted from 1. */
function failCreateBuffer(root: TgpuRoot, nth: number): void {
  const create = root.device.createBuffer.bind(root.device);
  let calls = 0;
  vi.spyOn(root.device, 'createBuffer').mockImplementation((descriptor) =>
    ++calls === nth ? injected() : create(descriptor),
  );
}

/** Ways one Privacy Filter call throws partway. */
const FAILURES: {
  name: string;
  /** Tokens of the failing call. */
  length: number;
  /** Arranges the failure and returns what undoes it. */
  arrange(root: TgpuRoot): () => void;
  error: string;
}[] = [
  {
    // The real case: a text long enough that an intermediate passes the
    // device limit, after the dispatches before it are queued.
    name: 'an intermediate is over the device limit',
    length: OVER_LIMIT_TOKENS,
    arrange(root) {
      const limits = new Proxy(root.device.limits, {
        get: (target, key) =>
          key === 'maxStorageBufferBindingSize'
            ? SMALL_BINDING_LIMIT
            : Reflect.get(target, key, target),
      });
      Object.defineProperty(root.device, 'limits', { value: limits, configurable: true });
      return () => Reflect.deleteProperty(root.device, 'limits');
    },
    error: 'maxStorageBufferBindingSize',
  },
  {
    name: 'the second upload fails',
    length: 5,
    arrange(root) {
      failCreateBuffer(root, 2);
      return () => vi.restoreAllMocks();
    },
    error: 'injected',
  },
  {
    name: 'the third upload fails',
    length: 5,
    arrange(root) {
      failCreateBuffer(root, 3);
      return () => vi.restoreAllMocks();
    },
    error: 'injected',
  },
  {
    name: 'the submit fails',
    length: 5,
    arrange(root) {
      vi.spyOn(root.device.queue, 'submit').mockImplementationOnce(injected);
      return () => vi.restoreAllMocks();
    },
    error: 'injected',
  },
];

describe.for(FAILURES)('Privacy Filter, when $name', ({ length, arrange, error }) => {
  it('runs the next call and holds no extra buffer', async () => {
    const { root } = await gpu();
    const build = CASES.find((c) => c.name === 'Privacy Filter')!.build;
    // A throwaway run of both lengths first: the device keeps the dims
    // uniforms of each for good.
    const throwaway = build(root);
    await throwaway.call(5);
    await throwaway.call(length);
    throwaway.dispose();

    const runner = build(root);
    try {
      const want = await runner.call(5);
      for (let i = 1; i < WARM_CALLS; i++) await runner.call(5);
      const warm = liveBufferSizes();

      const undo = arrange(root);
      onTestFinished(undo);
      await expect(runner.call(length)).rejects.toThrow(error);
      undo();

      root.device.pushErrorScope('validation');
      const got = await runner.call(5);
      expect(await root.device.popErrorScope()).toBeNull();
      expect(got).toEqual(want);
      expect(liveBufferSizes()).toEqual(warm);
    } finally {
      runner.dispose();
    }
  });
});
