import { describe, expect, it } from 'vitest';
import { splitSource } from '../../../src/zoo/versormt/chunks.ts';

// One id per word, the word's length, so a chunk shows which words it holds.
const encode = (text: string) =>
  text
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
  ])('$name', ({ text, budget, want }) => {
    expect(splitSource(text, 'en', encode, budget)).toEqual(want);
  });
});
