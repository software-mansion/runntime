import { describe, expect, it } from 'vitest';
import { createFbank, frameCount, MEL_BINS } from '../../../src/zoo/tinyasr/fbank.ts';

/** 0.2 s of two tones, 440 Hz and 3 kHz. */
const tones = Float32Array.from({ length: 3200 }, (_, i) => {
  const at = (hz: number) => Math.sin((2 * Math.PI * hz * i) / 16_000);
  return 0.5 * at(440) + 0.25 * at(3000);
});

/** What the reference's Rust filterbank gives for `tones`, by frame, at the
 *  bands below. The first and last frames reach past the clip's ends. */
const BANDS = [0, 12, 13, 40, 54, 55, 79];
const REFERENCE = {
  0: [-4.4806, 1.9232, 3.2588, -3.759, 6.1994, 3.0648, -4.5081],
  1: [-11.6786, -1.1499, 3.1023, -13.4987, 5.929, -2.3017, -15.9424],
  10: [-11.0482, -1.1475, 3.1021, -13.5104, 5.929, -2.3017, -15.9424],
  19: [-4.3802, 1.9816, 3.4048, -3.7779, 5.7552, 3.0553, -4.5272],
};

describe('TinyASR filterbank', () => {
  it('gives the values of the reference', () => {
    const mel = createFbank()(tones);
    expect(mel).toHaveLength(20 * MEL_BINS);
    for (const [frame, want] of Object.entries(REFERENCE)) {
      for (const [i, band] of BANDS.entries()) {
        const got = mel[Number(frame) * MEL_BINS + band]!;
        // The reference computes in f32: its quietest bands, 20 below the
        // loudest in the log, are off by its rounding.
        expect(Math.abs(got - want[i]!)).toBeLessThan(want[i]! < -9 ? 0.05 : 1e-3);
      }
    }
  });

  it('gives silence the floor, the log of the f32 epsilon', () => {
    const mel = createFbank()(new Float32Array(1600));
    expect(new Set(mel)).toEqual(new Set([Math.fround(Math.log(2 ** -23))]));
  });

  it.each([
    [0, 0],
    [79, 0],
    [80, 1],
    [239, 1],
    [240, 2],
    [16_000, 100],
  ])('gives %i samples %i frames', (samples, frames) => {
    expect(frameCount(samples)).toBe(frames);
    expect(createFbank()(new Float32Array(samples))).toHaveLength(frames * MEL_BINS);
  });
});
