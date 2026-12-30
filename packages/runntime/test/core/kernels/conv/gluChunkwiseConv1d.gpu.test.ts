import { describe, it } from 'vitest';
import { toArray } from '../../../../src/core/gpu/eval.ts';
import { gluChunkwiseConv1d } from '../../../../src/core/graph/ops.ts';
import { matrix } from '../../../../src/core/graph/value.ts';
import { expectClose, gpu, randomF32, requireFeature, roundF16, upload } from '../../../gpu.ts';

const { root, ex } = await gpu();

interface Case {
  name: string;
  rows: number;
  channels: number;
  kernel: number;
}

interface Weights {
  causal: Float32Array;
  causalBias: Float32Array;
  weight: Float32Array;
  bias: Float32Array;
  edgeScale: Float32Array;
}

/** The module from its definition, in f64: SwooshR(causal conv + centred conv
 *  · (1 + left edge + right edge)) over g = x[:C] · σ(x[C:]). */
function reference(x: Float32Array, w: Weights, c: Case): Float64Array {
  const { rows, channels: C, kernel: K } = c;
  const half = (K - 1) / 2;
  const g = (t: number, ch: number) =>
    t < 0 || t >= rows ? 0 : x[t * 2 * C + ch]! / (1 + Math.exp(-x[t * 2 * C + C + ch]!));
  const out = new Float64Array(rows * C);
  for (let t = 0; t < rows; t++) {
    for (let ch = 0; ch < C; ch++) {
      let causal = w.causalBias[ch]!;
      for (let k = 0; k <= half; k++) causal += w.causal[k * C + ch]! * g(t - half + k, ch);
      let centred = w.bias[ch]!;
      for (let k = 0; k < K; k++) centred += w.weight[k * C + ch]! * g(t - half + k, ch);
      let scale = 1;
      if (t < K) scale += w.edgeScale[t * C + ch]!;
      const fromEnd = rows - t;
      if (fromEnd <= K) scale += w.edgeScale[(2 * K - fromEnd) * C + ch]!;
      const y = causal + centred * scale;
      out[t * C + ch] = Math.log1p(Math.exp(y - 1)) - 0.08 * y - 0.313261687;
    }
  }
  return out;
}

describe('gluChunkwiseConv1d kernel', () => {
  // One route. The op rejects bad shapes (test/core/graph/ops/conv/conv1d.test.ts).
  it.for(
    (['f32', 'f16'] as const).flatMap((dtype) =>
      [
        { name: 'TinyASR stack 0: 192 channels, 31 taps', rows: 130, channels: 192, kernel: 31 },
        { name: 'TinyASR stack 3: 512 channels, 15 taps', rows: 41, channels: 512, kernel: 15 },
        { name: 'edges that overlap', rows: 20, channels: 8, kernel: 15 },
        { name: 'fewer frames than taps', rows: 5, channels: 8, kernel: 15 },
        { name: 'one frame', rows: 1, channels: 4, kernel: 3 },
        { name: 'one tap', rows: 6, channels: 8, kernel: 1 },
        ...(dtype === 'f32'
          ? [{ name: 'x past 2^24 elements', rows: 2100, channels: 4096, kernel: 3 }]
          : []),
      ].map((c) => ({ ...c, dtype })),
    ),
  )('$name, $dtype', async (c, ctx) => {
    if (c.dtype === 'f16') requireFeature(ctx, root, 'shader-f16');
    const { rows, channels: C, kernel: K, dtype } = c;
    // The reference sees the f16-rounded inputs the kernel reads.
    const round = dtype === 'f16' ? roundF16 : (v: Float32Array) => v;
    const x = round(randomF32(rows * 2 * C, 1));
    const w: Weights = {
      causal: round(randomF32(((K + 1) / 2) * C, 2)),
      causalBias: round(randomF32(C, 3)),
      weight: round(randomF32(K * C, 4)),
      bias: round(randomF32(C, 5)),
      edgeScale: round(randomF32(2 * K * C, 6)),
    };
    const put = (data: Float32Array, m: number) =>
      upload(root, data, { ...matrix(m, data.length / m), dtype });
    const y = gluChunkwiseConv1d(put(x, rows), {
      causal: put(w.causal, (K + 1) / 2),
      causalBias: put(w.causalBias, 1),
      weight: put(w.weight, K),
      bias: put(w.bias, 1),
      edgeScale: put(w.edgeScale, 2 * K),
    });
    // f16 output adds 2^-11 relative.
    const tol = dtype === 'f16' ? { atol: 1e-3, rtol: 2e-3 } : { atol: 5e-6, rtol: 1e-5 };
    expectClose(await toArray(y, ex), reference(x, w, c), tol);
  });
});
