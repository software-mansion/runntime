import type { TgpuRoot } from 'typegpu';
import { describe, expect, it } from 'vitest';
import { ReverbModel } from '../../../src/zoo/reverb/model.ts';
import { createReverbSpeaker, type Voice } from '../../../src/zoo/reverb/speaker.ts';
import { HiggsDecoder } from '../../../src/zoo/higgs/decoder.ts';

// The default 128 MiB binding limit. Reverb's widest row is its 8200
// logits in f32, so a pass runs at most 4092 rows. The codec decoder's widest
// buffer is 320·T + 1 rows of 96 values, so it decodes at most 1092 frames in
// f32 and 2184 in f16. Node has no WebGPU, and open() checks the lengths
// before it touches the device.
const root = {
  enabledFeatures: new Set(['shader-f16']),
  device: { features: new Set(), limits: { maxStorageBufferBindingSize: 2 ** 27 } },
} as unknown as TgpuRoot;

const tokenizer = { encode: () => [1, 2, 3] };
const speaker = createReverbSpeaker(root, new ReverbModel(), new HiggsDecoder(), tokenizer);

/** A voice of `frames` frames whose transcript is one letter per frame. */
const voice = (frames: number): Voice => ({
  codes: new Int32Array(8 * frames),
  frames,
  transcript: 'a'.repeat(frames),
  language: 'en',
});

describe('createReverbSpeaker', () => {
  it('refuses a text past the frames the codec decoder can bind', () => {
    // One frame per letter.
    expect(() => speaker.open('a'.repeat(1093), voice(10))).toThrow(
      expect.objectContaining({
        code: 'INVALID_ARGUMENT',
        message: expect.stringMatching(/1093 frames, more than the 1092 /),
      }),
    );
  });

  it('lets an f16 codec decoder take twice the frames', () => {
    const half = createReverbSpeaker(
      root,
      new ReverbModel(),
      new HiggsDecoder().half(root),
      tokenizer,
    );
    expect(() => half.open('a'.repeat(2185), voice(10))).toThrow(
      expect.objectContaining({
        code: 'INVALID_ARGUMENT',
        message: expect.stringMatching(/2185 frames, more than the 2184 /),
      }),
    );
  });

  it('refuses a voice and prompt past the rows a pass can bind', () => {
    // 3 prompt tokens and 4090 reference frames.
    expect(() => speaker.open('a'.repeat(60), voice(4090))).toThrow(
      expect.objectContaining({
        code: 'INVALID_ARGUMENT',
        message: expect.stringMatching(/4093 rows, more than the 4092 /),
      }),
    );
  });

  it("estimates the text's length from the voice's speech frames", () => {
    // 20 letters over 20 frames, 10 of them speech: half a frame per letter, so
    // 10910 letters need 5455 frames, not the 10910 the whole clip gives.
    const paced = { ...voice(20), speechFrames: 10 };
    expect(() => speaker.open('a'.repeat(10910), paced)).toThrow(
      expect.objectContaining({ message: expect.stringMatching(/5455 frames/) }),
    );
  });

  it('caps the speech frames at the whole clip', () => {
    const paced = { ...voice(10), speechFrames: 1000 };
    expect(() => speaker.open('a'.repeat(5455), paced)).toThrow(
      expect.objectContaining({ message: expect.stringMatching(/5455 frames/) }),
    );
  });

  it('refuses a text of fewer than two frames', () => {
    // 400 letters in one frame: 'a' gets 50·(0.0025 / 50)^⅓ = 1.8 frames.
    const dense = { ...voice(1), transcript: 'a'.repeat(400) };
    expect(() => speaker.open('a', dense)).toThrow(
      expect.objectContaining({
        code: 'INVALID_ARGUMENT',
        message: expect.stringMatching(/1 frame/),
      }),
    );
  });
});
