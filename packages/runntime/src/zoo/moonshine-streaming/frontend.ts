/** Moonshine v2 embedder (the checkpoint's `model.encoder.embedder`): raw
 *  16 kHz mono audio, reshaped on the CPU into non-overlapping 80-sample
 *  frames [T, 80] (5 ms, 200 Hz), → encoder frames [T/4, enc.hidden] (~50 Hz):
 *      per-frame CMVN → asinh(k·x) → linear [80 → d] (no bias) → silu
 *      → causal conv1 k=5 s=2 (d → 2d) → silu → causal conv2 k=5 s=2 (2d → d)
 *  CMVN (mean-center, divide by RMS, eps 1e-6) is exactly a bias-free
 *  LayerNorm with a weight of ones, a Buffer since the checkpoint has none.
 *  k is the checkpoint's learnable asinh compression scale, stored as log_k:
 *  the asinh kernel takes exp(log_k) and multiplies by it. Both convs
 *  left-pad kernel−1 zeros (causal), so each keeps ceil(T/2) frames; no
 *  activation after conv2. */

import { asinh, layerNorm, nn, silu, type Value } from '../../core/internal.ts';
import type { MoonshineStreamingConfig } from './config.ts';

const K = 5;
const S = 2;
const PAD = K - 1;

export function frontendFrames(
  samples: number,
  frameLen: number,
): { input: number; conv1: number; conv2: number } {
  if (!Number.isInteger(samples) || samples < frameLen || samples % frameLen !== 0) {
    throw new Error(
      `frontendFrames: samples ${samples} must be a positive multiple of frameLen ${frameLen}`,
    );
  }
  const input = samples / frameLen;
  const conv1 = Math.floor((input - 1) / S) + 1; // causal stride-2: ceil(T/2)
  return { input, conv1, conv2: Math.floor((conv1 - 1) / S) + 1 };
}

/** CMVN's eps. */
const CMVN_EPS = 1e-6;

/** The asinh compression asinh(exp(log_k) · x). `log_k` stays f32 in an
 *  f16 model, as the kernel reads it. */
class Compression extends nn.Module {
  readonly log_k = new nn.Parameter({ elems: 1, dtype: 'f32', dims: [1] }, undefined, true);
  forward(x: Value): Value {
    return asinh(x, { logScale: this.log_k.value });
  }
}

export class StreamingEmbedder extends nn.Module {
  readonly cmvn: nn.Buffer;
  readonly comp = new Compression();
  readonly linear: nn.Linear;
  readonly conv1: nn.Conv1d;
  readonly conv2: nn.Conv1d;
  constructor(cfg: MoonshineStreamingConfig) {
    super();
    const d = cfg.enc.hidden;
    this.cmvn = new nn.Buffer(new Float32Array(cfg.frameLen).fill(1), {
      elems: cfg.frameLen,
      dtype: 'f32',
      dims: [cfg.frameLen],
    });
    this.linear = new nn.Linear(cfg.frameLen, d, { bias: false });
    this.conv1 = new nn.Conv1d(d, 2 * d, K, { stride: S, padLeft: PAD });
    this.conv2 = new nn.Conv1d(2 * d, d, K, { stride: S, padLeft: PAD });
  }
  forward(x: Value): Value {
    const compressed = this.comp.forward(layerNorm(x, this.cmvn.value, CMVN_EPS));
    const h = silu(this.conv1.forward(silu(this.linear.forward(compressed))));
    return this.conv2.forward(h);
  }
}
