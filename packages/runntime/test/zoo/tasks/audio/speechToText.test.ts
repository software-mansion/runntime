import { describe, expect, it } from 'vitest';
import { languageOf } from '../../../../src/zoo/tasks/audio/speechToText.ts';

describe('languageOf', () => {
  it.each([
    { arch: 'moonshine', options: {}, language: 'en' },
    { arch: 'moonshine-streaming', options: { language: 'en' }, language: 'en' },
    { arch: 'whisper', options: {}, language: 'en' },
    { arch: 'whisper', options: { language: 'pl' }, language: 'pl' },
    { arch: 'tinyasr', options: {}, language: 'en' },
    { arch: 'tinyasr', options: { language: 'pt' }, language: 'pt' },
  ] as const)('gives $language for $options on $arch', ({ arch, options, language }) => {
    expect(languageOf('transcribe', arch, options)).toBe(language);
  });

  it.each([
    { name: 'a language Moonshine does not speak', arch: 'moonshine', language: 'pl' },
    { name: 'a language TinyASR does not speak', arch: 'tinyasr', language: 'pl' },
    { name: 'a language the runner does not know', arch: 'whisper', language: 'xx' },
  ] as const)('rejects $name', ({ arch, language }) => {
    // @ts-expect-error: 'xx' is not a SpeechLanguage.
    expect(() => languageOf('transcribe', arch, { language })).toThrow(
      expect.objectContaining({ code: 'INVALID_ARGUMENT' }),
    );
  });
});
