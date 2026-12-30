/** Kaldi's log-mel filterbank on the CPU, as TinyASR's reference computes it:
 *  16 kHz mono audio to 80 mel bands every 10 ms. Each 25 ms window has its
 *  mean removed, is pre-emphasized and weighted by Povey's window; its power
 *  spectrum goes through triangular filters and a natural log. Frame i is
 *  centred on sample 160·i + 80, and samples past either end are mirrored. */

/** Mel bands per frame. */
export const MEL_BINS = 80;
/** Samples between two frames, 10 ms. */
const HOP = 160;
/** Samples per window, 25 ms. */
const WINDOW = 400;
/** Points of the real FFT; the window is zero-padded to it. */
const N_FFT = 512;
/** Points of the complex FFT the real one packs into. */
const HALF = N_FFT / 2;
const SAMPLE_RATE = 16_000;
/** The filters span these frequencies. */
const LOW_HZ = 20;
const HIGH_HZ = 7600;
const PRE_EMPHASIS = 0.97;
/** Povey's window is a Hann window to this power. */
const WINDOW_POWER = 0.85;
/** Energy floor before the log, f32's machine epsilon. */
const ENERGY_FLOOR = 2 ** -23;

/** Frames of a clip of `samples` samples. */
export function frameCount(samples: number): number {
  return Math.floor((samples + HOP / 2) / HOP);
}

const hzToMel = (hz: number) => 1127 * Math.log(1 + hz / 700);

/** One band: the weights of the FFT bins from `first` on. */
interface MelFilter {
  first: number;
  weights: number[];
}

/** Triangles evenly spaced on the mel scale. The reference leaves out the
 *  Nyquist bin, which lies past every triangle. */
function melFilters(): MelFilter[] {
  const low = hzToMel(LOW_HZ);
  const step = (hzToMel(HIGH_HZ) - low) / (MEL_BINS + 1);
  return Array.from({ length: MEL_BINS }, (_, band) => {
    const centre = low + (band + 1) * step;
    const filter: MelFilter = { first: 0, weights: [] };
    for (let bin = 0; bin < HALF; bin++) {
      const weight = 1 - Math.abs(hzToMel((bin * SAMPLE_RATE) / N_FFT) - centre) / step;
      if (weight <= 0) continue;
      if (filter.weights.length === 0) filter.first = bin;
      filter.weights.push(weight);
    }
    return filter;
  });
}

/** In-place radix-2 FFT of HALF complex points. `cos` and `sin` hold
 *  e^(−2πik/N_FFT). */
function complexFft(
  re: Float64Array,
  im: Float64Array,
  cos: Float64Array,
  sin: Float64Array,
): void {
  // Bit-reversed order, then butterflies from the smallest blocks up.
  for (let i = 1, j = 0; i < HALF; i++) {
    let bit = HALF >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j |= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j]!, re[i]!];
      [im[i], im[j]] = [im[j]!, im[i]!];
    }
  }
  for (let size = 2; size <= HALF; size *= 2) {
    const step = N_FFT / size;
    for (let at = 0; at < HALF; at += size) {
      for (let k = 0; k < size / 2; k++) {
        const a = at + k;
        const b = a + size / 2;
        const c = cos[k * step]!;
        const s = sin[k * step]!;
        const xr = re[b]! * c - im[b]! * s;
        const xi = re[b]! * s + im[b]! * c;
        re[b] = re[a]! - xr;
        im[b] = im[a]! - xi;
        re[a]! += xr;
        im[a]! += xi;
      }
    }
  }
}

/** Builds the feature extractor. Its tables are made once; each call gives
 *  the clip's frames, row-major [frameCount(samples), MEL_BINS]. */
export function createFbank(): (audio: Float32Array) => Float32Array {
  const filters = melFilters();
  const window = Float64Array.from(
    { length: WINDOW },
    (_, i) => (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WINDOW - 1))) ** WINDOW_POWER,
  );
  const cos = Float64Array.from({ length: HALF }, (_, k) => Math.cos((-2 * Math.PI * k) / N_FFT));
  const sin = Float64Array.from({ length: HALF }, (_, k) => Math.sin((-2 * Math.PI * k) / N_FFT));
  const frame = new Float64Array(WINDOW);
  const re = new Float64Array(HALF);
  const im = new Float64Array(HALF);
  const power = new Float64Array(HALF);

  return (audio) => {
    const frames = frameCount(audio.length);
    const out = new Float32Array(frames * MEL_BINS);
    for (let f = 0; f < frames; f++) {
      const start = f * HOP + HOP / 2 - WINDOW / 2;
      let sum = 0;
      for (let i = 0; i < WINDOW; i++) {
        let at = start + i;
        while (at < 0 || at >= audio.length) at = at < 0 ? -at - 1 : 2 * audio.length - 1 - at;
        frame[i] = audio[at]!;
        sum += frame[i]!;
      }
      const mean = sum / WINDOW;
      // Even samples go to the real part, odd ones to the imaginary part.
      re.fill(0);
      im.fill(0);
      let previous = frame[0]! - mean;
      for (let i = 0; i < WINDOW; i++) {
        const sample = frame[i]! - mean;
        const value = (sample - PRE_EMPHASIS * previous) * window[i]!;
        previous = sample;
        if (i % 2 === 0) re[i / 2] = value;
        else im[(i - 1) / 2] = value;
      }
      complexFft(re, im, cos, sin);
      for (let k = 0; k < HALF; k++) {
        const mirror = (HALF - k) % HALF;
        // The even samples' spectrum, and the odd ones' turned by e^(−2πik/N).
        const evenRe = (re[k]! + re[mirror]!) / 2;
        const evenIm = (im[k]! - im[mirror]!) / 2;
        const oddRe = (im[k]! + im[mirror]!) / 2;
        const oddIm = (re[mirror]! - re[k]!) / 2;
        const xr = evenRe + oddRe * cos[k]! - oddIm * sin[k]!;
        const xi = evenIm + oddRe * sin[k]! + oddIm * cos[k]!;
        power[k] = xr * xr + xi * xi;
      }
      for (const [band, { first, weights }] of filters.entries()) {
        let energy = 0;
        for (let i = 0; i < weights.length; i++) energy += weights[i]! * power[first + i]!;
        out[f * MEL_BINS + band] = Math.log(Math.max(energy, ENERGY_FLOOR));
      }
    }
    return out;
  };
}
