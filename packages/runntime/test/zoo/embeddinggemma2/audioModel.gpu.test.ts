import { afterAll, describe, expect, it, vi } from 'vitest';
import { gpuExecutor, toArray } from '../../../src/core/gpu/eval.ts';
import { toHwc, toHwc4 } from '../../../src/core/graph/ops.ts';
import { tensor3d } from '../../../src/core/graph/value.ts';
import { CpuParameter } from '../../../src/core/nn/module.ts';
import {
  bufferSource,
  fromSafetensors,
  memoryStateDict,
} from '../../../src/core/weights/safetensors.ts';
import { encodeAudio, logMel } from '../../../src/zoo/embeddinggemma2/audioEncoder.ts';
import { EmbeddingGemma2AudioModel } from '../../../src/zoo/embeddinggemma2/audioModel.ts';
import { EMBEDDINGGEMMA2_TEXT } from '../../../src/zoo/embeddinggemma2/config.ts';
import {
  expectClose,
  gpu,
  liveBuffers,
  randomF32,
  requireFeature,
  roundF16,
  upload,
} from '../../gpu.ts';
import { checkpoint } from '../../core/weights/checkpoint.ts';
import { loadRandomWeights } from '../randomWeights.ts';
import { AUDIO, audioFile } from './towerCheckpoints.ts';

const { root, ex } = await gpu();

const ATTN = 'audio_tower.layers.0.self_attn';
const PARTS = ['q_proj', 'k_proj', 'v_proj'];
const { hidden, mels, convKernel, eps, window } = AUDIO;
const [c0, c1] = AUDIO.convChannels;
/** Bounds q, k and v share, as the hook requires. The input range is
 *  narrower than the random input's [-2, 2), the output range wide enough
 *  that some outputs fall inside it. */
const BOUNDS = { input_min: -0.5, input_max: 0.5, output_min: -1, output_max: 1 };

const weights = PARTS.map((_, i) => randomF32(hidden * hidden, i + 1));
const SUB = 'audio_tower.subsample_conv_projection';
const DEPTHWISE = 'audio_tower.layers.0.lconv1d.depthwise_conv1d.weight';
/** The subsample convs and their norms, and a depthwise conv, in torch's
 *  layout. */
const conv0 = randomF32(c0 * 9, 10);
const conv1 = randomF32(c1 * c0 * 9, 11);
const norm0 = randomF32(c0, 12);
const norm1 = randomF32(c1, 13);
const depthwise = randomF32(hidden * convKernel, 14);
const sd = await fromSafetensors(bufferSource(audioFile()));
const tensors = memoryStateDict({
  [`${SUB}.layer0.conv.weight`]: { data: conv0, shape: [c0, 1, 3, 3] },
  [`${SUB}.layer0.norm.weight`]: norm0,
  [`${SUB}.layer1.conv.weight`]: { data: conv1, shape: [c1, c0, 3, 3] },
  [`${SUB}.layer1.norm.weight`]: norm1,
  [DEPTHWISE]: { data: depthwise, shape: [hidden, 1, convKernel] },
  ...Object.fromEntries(
    PARTS.flatMap((part, i) => [
      [`${ATTN}.${part}.linear.weight`, { data: weights[i]!, shape: [hidden, hidden] }],
      ...Object.entries(BOUNDS).map(([name, value]) => [
        `${ATTN}.${part}.${name}`,
        Float32Array.of(value),
      ]),
    ]),
  ),
}).tensors;
for (const [name, tensor] of tensors) sd.tensors.set(name, tensor);
const model = new EmbeddingGemma2AudioModel(AUDIO);
await model.loadStateDict(sd, { root });
afterAll(() => model.dispose());

const clamp = (x: number, lo: number, hi: number) => Math.min(Math.max(x, lo), hi);

describe('EmbeddingGemma2AudioModel on the GPU', () => {
  it('projects q, k and v with the input and the output clamped to the bounds', async () => {
    const rows = 3;
    const x = randomF32(rows * hidden, 9).map((v) => 2 * v);
    // Per row: q, then k, then v, each W · x with x clamped to the input
    // bounds and the result to the output bounds.
    const want: number[] = [];
    for (let r = 0; r < rows; r++) {
      for (const w of weights) {
        for (let o = 0; o < hidden; o++) {
          let s = 0;
          for (let i = 0; i < hidden; i++) {
            const xi = clamp(x[r * hidden + i]!, BOUNDS.input_min, BOUNDS.input_max);
            s += w[o * hidden + i]! * xi;
          }
          want.push(clamp(s, BOUNDS.output_min, BOUNDS.output_max));
        }
      }
    }
    const attn = model.audio_tower.layers.items[0]!.self_attn;
    const y = attn.project(upload(root, x, [rows, hidden]));
    expectClose(await toArray(y, ex), want, { atol: 1e-5, rtol: 1e-4 });
  });

  /** torch's Conv2d(3×3, stride 2, padding 1, no bias) on x [cIn, h, w],
   *  LayerNorm over channels with no bias, then ReLU, in f64. Returns
   *  [cOut, hOut, wOut]. */
  function convLayerRef(
    x: ArrayLike<number>,
    weight: Float32Array,
    norm: Float32Array,
    [cIn, h, w]: [number, number, number],
    cOut: number,
  ) {
    const hOut = Math.floor((h - 1) / 2) + 1;
    const wOut = Math.floor((w - 1) / 2) + 1;
    const out = new Float64Array(cOut * hOut * wOut);
    for (let oy = 0; oy < hOut; oy++) {
      for (let ox = 0; ox < wOut; ox++) {
        const pixel = new Float64Array(cOut);
        for (let o = 0; o < cOut; o++) {
          for (let c = 0; c < cIn; c++) {
            for (let ky = 0; ky < 3; ky++) {
              for (let kx = 0; kx < 3; kx++) {
                const [iy, ix] = [2 * oy - 1 + ky, 2 * ox - 1 + kx];
                if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
                pixel[o]! += weight[((o * cIn + c) * 3 + ky) * 3 + kx]! * x[(c * h + iy) * w + ix]!;
              }
            }
          }
        }
        const mean = pixel.reduce((a, b) => a + b) / cOut;
        const variance = pixel.reduce((a, b) => a + (b - mean) ** 2, 0) / cOut;
        for (let o = 0; o < cOut; o++) {
          const normed = ((pixel[o]! - mean) / Math.sqrt(variance + eps)) * norm[o]!;
          out[(o * hOut + oy) * wOut + ox] = Math.max(normed, 0);
        }
      }
    }
    return { out, hOut, wOut };
  }

  // 7 frames: an odd count, so both convs round their output up.
  const frames = 7;
  const mel = randomF32(frames * mels, 20);

  /** [token, frequency, channel] rows of the two subsample layers on the
   *  [frames, mels] image `image`, in f64. */
  function subsampleRef(
    image: Float32Array,
    weights: { conv0: Float32Array; norm0: Float32Array; conv1: Float32Array; norm1: Float32Array },
  ) {
    const first = convLayerRef(image, weights.conv0, weights.norm0, [1, frames, mels], c0);
    const second = convLayerRef(
      first.out,
      weights.conv1,
      weights.norm1,
      [c0, first.hOut, first.wOut],
      c1,
    );
    const want = new Float64Array(second.out.length);
    const pixels = second.hOut * second.wOut;
    for (let c = 0; c < c1; c++) {
      for (let p = 0; p < pixels; p++) want[p * c1 + c] = second.out[c * pixels + p]!;
    }
    return want;
  }

  it('runs the two subsample convs as conv, LayerNorm over channels and ReLU', async () => {
    const want = subsampleRef(mel, { conv0, norm0, conv1, norm1 });
    const sub = model.audio_tower.subsample_conv_projection;
    const x = toHwc4(upload(root, mel, tensor3d(1, frames, mels)), 'f32');
    const y = toHwc(sub.layer1.forward(sub.layer0.forward(x)));
    expect(y.shape.dims).toEqual([2, mels / 4, c1]);
    expectClose(await toArray(y, ex), want, { atol: 1e-5, rtol: 1e-4 });
  });

  /** The subsample weights as the F16 file holds them. */
  const f16Weights = {
    conv0: roundF16(conv0),
    norm0: roundF16(norm0),
    conv1: roundF16(conv1),
    norm1: roundF16(norm1),
  };

  /** A model that half() retyped, loaded from the F16 file: f16 conv and norm
   *  weights for the subsample, zeros for the rest. Needs shader-f16. The
   *  caller disposes it. */
  async function loadHalved(): Promise<EmbeddingGemma2AudioModel> {
    const halved = new EmbeddingGemma2AudioModel(AUDIO).half(root);
    const file = await fromSafetensors(bufferSource(audioFile()));
    const stored = await checkpoint('F16', {
      [`${SUB}.layer0.conv.weight`]: { values: [...conv0], shape: [c0, 1, 3, 3] },
      [`${SUB}.layer0.norm.weight`]: { values: [...norm0], shape: [c0] },
      [`${SUB}.layer1.conv.weight`]: { values: [...conv1], shape: [c1, c0, 3, 3] },
      [`${SUB}.layer1.norm.weight`]: { values: [...norm1], shape: [c1] },
    });
    for (const [name, tensor] of stored.tensors) file.tensors.set(name, tensor);
    await halved.loadStateDict(file, { root });
    return halved;
  }

  it('runs the subsample of a halved model in f32, on the f16 weights of its file', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const halved = await loadHalved();
    try {
      const sub = halved.audio_tower.subsample_conv_projection;
      // An f16 weight is an f32 value, so it loads as it is.
      expect([...(await toArray(sub.layer1.norm.weight.value, ex))]).toEqual([...roundF16(norm1)]);
      const want = subsampleRef(mel, f16Weights);
      const x = toHwc4(upload(root, mel, tensor3d(1, frames, mels)), 'f32');
      const y = toHwc(sub.layer1.forward(sub.layer0.forward(x)));
      expect(y.shape.dtype).toBe('f32');
      // The same tolerance as the f32 model: an f16 sum is past it.
      expectClose(await toArray(y, ex), want, { atol: 1e-5, rtol: 1e-4 });
    } finally {
      halved.dispose();
    }
  });

  it('encodes a clip on a halved model: the subsample in f32, the layers in f16', async (ctx) => {
    requireFeature(ctx, root, 'shader-f16');
    const halved = await loadHalved();
    try {
      // The fewest samples that make `frames` frames: 161 for the first, 160
      // for each one after.
      const clip = randomF32(161 + (frames - 1) * 160, 21);
      const forward = vi.spyOn(halved, 'forward');
      const subsample = vi.spyOn(halved.audio_tower.subsample_conv_projection.layer1, 'forward');
      const tokens = await encodeAudio(halved, clip, ex);
      // 7 frames halve twice, rounding up, to 2 tokens.
      expect(forward.mock.results[0]!.value.shape).toMatchObject({
        dtype: 'f16',
        dims: [2, EMBEDDINGGEMMA2_TEXT.hidden],
      });
      expect(tokens.length).toBe(2 * EMBEDDINGGEMMA2_TEXT.hidden);
      expect([...tokens].every(Number.isFinite)).toBe(true);

      // The same call again, reading the subsample's output of that forward
      // in place of the tokens.
      forward.mockImplementationOnce((image) => {
        EmbeddingGemma2AudioModel.prototype.forward.call(halved, image);
        return toHwc(subsample.mock.results[1]!.value);
      });
      const rows = await encodeAudio(halved, clip, ex);
      const want = subsampleRef(logMel(clip, frames, mels), f16Weights);
      // The f32 model's tolerance: frames uploaded as f16 are past it.
      expectClose(rows, want, { atol: 1e-5, rtol: 1e-4 });
    } finally {
      halved.dispose();
    }
  });

  it('loads the depthwise conv from torch [hidden, 1, taps] as taps of every channel', async () => {
    const want = new Float32Array(depthwise.length);
    for (let c = 0; c < hidden; c++) {
      for (let k = 0; k < convKernel; k++) want[k * hidden + c] = depthwise[c * convKernel + k]!;
    }
    const { weight } = model.audio_tower.layers.items[0]!.lconv1d.depthwise_conv1d;
    expect(weight.shape.dims).toEqual([convKernel, hidden]);
    expectClose(await toArray(weight.value, ex), want, { atol: 0, rtol: 0 });
  });

  /** A model with random weights and bounds too wide to clamp, so every
   *  layer's distance bias reaches the tokens. The caller disposes it. */
  function randomModel(): EmbeddingGemma2AudioModel {
    const random = new EmbeddingGemma2AudioModel(AUDIO);
    loadRandomWeights(random, root);
    for (const [name, p] of random.namedParameters()) {
      if (!(p instanceof CpuParameter)) continue;
      p.bindData(Float32Array.of(name.endsWith('_min') ? -1e4 : 1e4));
    }
    return random;
  }

  /** Sinusoidal rows for key distances 0 … window − 1 [window, hidden]:
   *  distance j, column i < hidden / 2 is sin(j · 10000^(−i / (hidden / 2 − 1))),
   *  column hidden / 2 + i its cosine. */
  function sinusoidRef(): Float64Array {
    const half = hidden / 2;
    const out = new Float64Array(window * hidden);
    for (let j = 0; j < window; j++) {
      for (let i = 0; i < half; i++) {
        const angle = j * 10000 ** (-i / (half - 1));
        out[j * hidden + i] = Math.sin(angle);
        out[j * hidden + half + i] = Math.cos(angle);
      }
    }
    return out;
  }

  // 7 frames of samples: 161 for the first, 160 for each one after.
  const clip = randomF32(161 + 6 * 160, 22);

  it('hands each layer its relative_k_proj of the sinusoidal rows as the distance bias', async () => {
    const random = randomModel();
    const layers = random.audio_tower.layers.items;
    const spies = layers.map((layer) => vi.spyOn(layer, 'forward'));
    try {
      // The first call frees relative_k_proj, so its weights are read before.
      const weights = await Promise.all(
        layers.map((layer) => toArray(layer.self_attn.relative_k_proj.weight.value, ex)),
      );
      await encodeAudio(random, clip, ex);
      const positions = sinusoidRef();
      for (const [index, weight] of weights.entries()) {
        // Linear keeps W as [in, out]: rel[j, o] = Σ_i positions[j, i] · W[i, o].
        const want = new Float64Array(window * hidden);
        for (let j = 0; j < window; j++) {
          for (let o = 0; o < hidden; o++) {
            let s = 0;
            for (let i = 0; i < hidden; i++) {
              s += positions[j * hidden + i]! * weight[i * hidden + o]!;
            }
            want[j * hidden + o] = s;
          }
        }
        const rel = spies[index]!.mock.calls[0]![1];
        expect(rel.shape).toMatchObject({ dtype: 'f32', dims: [window, hidden] });
        expectClose(await toArray(rel, ex), want, { atol: 1e-5, rtol: 1e-4 });
      }
    } finally {
      random.dispose();
    }
  });

  it('frees relative_k_proj after the first call, with the tokens of the first call every call', async () => {
    const random = randomModel();
    const counts: number[] = [];
    const counted = gpuExecutor(root, { perf: { onSubmit: (n) => counts.push(n) } });
    const layers = random.audio_tower.layers.items;
    const weights = layers.map((layer) =>
      root.unwrap(layer.self_attn.relative_k_proj.weight.value.buffer),
    );
    const matmuls = layers.map((layer) => vi.spyOn(layer.self_attn.relative_k_proj, 'forward'));
    try {
      const tokens = await encodeAudio(random, clip, counted);
      // The first call computes the bias rows in a submit of its own.
      expect(counts).toEqual([AUDIO.layers, expect.any(Number)]);
      const perCall = counts[1]!;
      const live = liveBuffers();
      for (const [i, layer] of layers.entries()) {
        expect(layer.self_attn.relative_k_proj.weight.loaded).toBe(false);
        expect(live.has(weights[i]!)).toBe(false);
      }

      for (let call = 0; call < 2; call++) {
        counts.length = 0;
        expectClose(await encodeAudio(random, clip, counted), tokens, { atol: 0, rtol: 0 });
        expect(counts).toEqual([perCall]);
      }
      for (const matmul of matmuls) expect(matmul).toHaveBeenCalledTimes(1);
      // The rows came from the weights of this load.
      await expect(random.loadStateDict(sd, { root })).rejects.toThrow(
        'dispose() before loading again',
      );
    } finally {
      random.dispose();
      counted.dispose();
    }
  });
});
