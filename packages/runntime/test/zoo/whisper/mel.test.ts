import { describe, expect, it } from 'vitest';
import { createLogMel, createPowerSpectrum } from '../../../src/zoo/whisper/mel.ts';
import { randomF32 } from '../../gpu.ts';

/** |Σ x[n] e^(−2πikn/N)|², straight from the DFT formula. */
function naivePower(x: Float64Array): Float64Array {
  const n = x.length;
  return Float64Array.from({ length: n / 2 + 1 }, (_, k) => {
    let re = 0;
    let im = 0;
    for (let j = 0; j < n; j++) {
      re += x[j]! * Math.cos((2 * Math.PI * k * j) / n);
      im -= x[j]! * Math.sin((2 * Math.PI * k * j) / n);
    }
    return re * re + im * im;
  });
}

describe('whisper log-mel', () => {
  it.each([
    { name: 'random samples', frame: Float64Array.from(randomF32(400, 3)) },
    { name: 'an impulse', frame: Float64Array.from({ length: 400 }, (_, i) => (i === 0 ? 1 : 0)) },
    {
      name: 'a 440 Hz tone',
      frame: Float64Array.from({ length: 400 }, (_, i) =>
        Math.sin((2 * Math.PI * 440 * i) / 16000),
      ),
    },
  ])('power spectrum of $name matches the DFT', ({ frame }) => {
    const got = new Float64Array(201);
    createPowerSpectrum()(frame, got);
    const want = naivePower(frame);
    for (let k = 0; k < 201; k++) expect(got[k]).toBeCloseTo(want[k]!, 8);
  });

  it('gives silence the floor value everywhere', () => {
    const mel = createLogMel()(new Float32Array(16000));
    // log10(1e-10) = −10, the max too, so (−10 + 4) / 4.
    expect(new Set(mel)).toEqual(new Set([-1.5]));
  });
});
