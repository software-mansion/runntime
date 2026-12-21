import { afterEach, describe, expect, it, vi } from 'vitest';
import { splitSource } from '../../../src/zoo/versormt/chunks.ts';

// One id per word, the word's length, so a chunk shows which words it holds.
// Zero-width spaces encode to nothing, as a tokenizer that drops them would.
const encode = (text: string) =>
  text
    .replaceAll('\u200b', '')
    .split(/\s+/)
    .filter(Boolean)
    .map((word) => word.length);

describe('splitSource', () => {
  it.each([
    {
      name: 'gives each sentence a chunk',
      text: 'Aa bb. Cc dd.',
      budget: 10,
      want: [
        { ids: [2, 3], after: ' ' },
        { ids: [2, 3], after: '' },
      ],
    },
    {
      name: 'keeps the line breaks between paragraphs and drops the spaces',
      text: 'One.  \n\n  Two.',
      budget: 10,
      want: [
        { ids: [4], after: '\n\n' },
        { ids: [4], after: '' },
      ],
    },
    {
      name: 'cuts a sentence longer than the budget into budget-token pieces',
      text: 'a b c d e. Hi.',
      budget: 2,
      want: [
        { ids: [1, 1], after: ' ' },
        { ids: [1, 1], after: ' ' },
        { ids: [2], after: ' ' },
        { ids: [3], after: '' },
      ],
    },
    {
      name: 'drops the whitespace around the text',
      text: '  One.  ',
      budget: 10,
      want: [{ ids: [4], after: '' }],
    },
    {
      name: 'skips a first paragraph that encodes to nothing',
      text: '\u200b\n\nOne.',
      budget: 10,
      want: [{ ids: [4], after: '' }],
    },
    {
      name: 'keeps one break around a middle paragraph that encodes to nothing',
      text: 'One.\n\n\u200b\n\nTwo.',
      budget: 10,
      want: [
        { ids: [4], after: '\n\n' },
        { ids: [4], after: '' },
      ],
    },
    {
      name: 'ends without a break when the last paragraph encodes to nothing',
      text: 'One.\n\n\u200b',
      budget: 10,
      want: [{ ids: [4], after: '' }],
    },
    {
      name: 'gives no chunk when nothing encodes',
      text: '\u200b',
      budget: 10,
      want: [],
    },
  ])('$name', ({ text, budget, want }) => {
    expect(splitSource(text, 'en', encode, budget)).toEqual(want);
  });
});

// React Native (Hermes) has an Intl without Segmenter, or no Intl at all.
describe.each([
  { name: 'without Intl.Segmenter', intl: {} },
  { name: 'without Intl', intl: undefined },
])('splitSource $name', ({ intl }) => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it.each([
    {
      name: 'splits paragraphs at line breaks and sentences at . ! ? and …',
      language: 'en',
      text: 'Aa bb. Cc!  Dd ee? Ff…\n\nGg hhh.\nIi',
      want: [
        { ids: [2, 3], after: ' ' },
        { ids: [3], after: ' ' },
        { ids: [2, 3], after: ' ' },
        { ids: [3], after: '\n\n' },
        { ids: [2, 4], after: '\n' },
        { ids: [2], after: '' },
      ],
    },
    {
      name: 'keeps closing quotes and brackets with their sentence',
      language: 'de',
      text: '„Aa.“ (Bb!) »Cc?« ‚Dd.‘ ›Ee.‹ Ff.',
      want: [
        { ids: [5], after: ' ' },
        { ids: [5], after: ' ' },
        { ids: [5], after: ' ' },
        { ids: [5], after: ' ' },
        { ids: [5], after: ' ' },
        { ids: [3], after: '' },
      ],
    },
    {
      name: 'does not split at a mark with no whitespace after it',
      language: 'en',
      text: 'Pi is 3.14 or a.b. Yes.',
      want: [
        { ids: [2, 2, 4, 2, 4], after: ' ' },
        { ids: [4], after: '' },
      ],
    },
    {
      name: 'splits Greek at its question mark, ;',
      language: 'el',
      text: 'Αα ββ; Γγ\u037e Δδ.',
      want: [
        { ids: [2, 3], after: ' ' },
        { ids: [3], after: ' ' },
        { ids: [3], after: '' },
      ],
    },
    {
      name: 'does not split other languages at ;',
      language: 'en',
      text: 'Aa; bb.',
      want: [{ ids: [3, 3], after: '' }],
    },
    {
      name: 'gives no chunk for an empty text',
      language: 'en',
      text: '',
      want: [],
    },
  ])('$name', ({ language, text, want }) => {
    vi.stubGlobal('Intl', intl);
    expect(splitSource(text, language, encode, 10)).toEqual(want);
  });

  it.each([
    { language: 'en', text: 'One two. Three! Four?\n\nFive six. Seven.' },
    { language: 'de', text: 'Hallo. Wie geht es dir? Gut!' },
    { language: 'es', text: '¿Qué tal? ¡Bien! Vale.' },
    { language: 'el', text: 'Τι κάνεις; Καλά. Ναι!' },
  ])(
    'gives the chunks Intl.Segmenter gives for plain $language sentences',
    ({ language, text }) => {
      const want = splitSource(text, language, encode, 10);
      vi.stubGlobal('Intl', intl);
      expect(splitSource(text, language, encode, 10)).toEqual(want);
    },
  );
});
