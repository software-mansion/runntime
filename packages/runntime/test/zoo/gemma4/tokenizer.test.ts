/** The Gemma 4 chat format against what the checkpoint's own template
 *  renders with thinking off, and the tokenizer on a tiny tokenizer.json. */
import { describe, expect, it } from 'vitest';
import {
  createGemma4Tokenizer,
  formatGemma4Chat,
  type Gemma4Message,
} from '../../../src/zoo/gemma4/tokenizer.ts';
import { FIRST_BYTE, idsOf, SPECIAL, tinyTokenizerJson } from './tinyTokenizer.ts';

const user = (content: string): Gemma4Message => ({ role: 'user', content });

describe('formatGemma4Chat', () => {
  it.each([
    [
      'one user turn, trimmed',
      [user('Hi  there \n')],
      '<bos><|turn>user\nHi  there<turn|>\n<|turn>model\n',
    ],
    [
      'a system message and turns',
      [
        { role: 'system', content: ' S ' },
        user('A'),
        { role: 'assistant', content: ' B ' },
        user('C'),
      ],
      '<bos><|turn>system\nS<turn|>\n<|turn>user\nA<turn|>\n<|turn>model\nB<turn|>\n<|turn>user\nC<turn|>\n<|turn>model\n',
    ],
    [
      "an assistant's thinking dropped, a user's kept",
      [
        user('<|channel>x<channel|>A'),
        {
          role: 'assistant',
          content: '<|channel>thought\nplan<channel|> B <|channel>more<channel|>C',
        },
      ],
      '<bos><|turn>user\n<|channel>x<channel|>A<turn|>\n<|turn>model\nB C<turn|>\n<|turn>model\n',
    ],
    [
      'thinking left open dropped to the end',
      [{ role: 'assistant', content: 'A<|channel>thought\nplan' }],
      '<bos><|turn>model\nA<turn|>\n<|turn>model\n',
    ],
    [
      'an end of thinking on its own dropped',
      [{ role: 'assistant', content: 'A<channel|>B' }],
      '<bos><|turn>model\nAB<turn|>\n<|turn>model\n',
    ],
  ] as const)('%s', (_, messages, want) => {
    expect(formatGemma4Chat(messages)).toBe(want);
  });
});

describe('createGemma4Tokenizer', () => {
  const tokenizer = createGemma4Tokenizer(tinyTokenizerJson(512, true));
  const CHAT = '<bos><|turn>user\nHi there<turn|>\n<|turn>model\n';

  it('encodes the markers as their single ids and adds nothing', () => {
    expect(tokenizer.encode(CHAT)).toEqual(idsOf(CHAT));
  });

  it('decodes without the special tokens', () => {
    expect(tokenizer.decode(idsOf(CHAT))).toBe('user\nHi there\nmodel\n');
  });

  // tokenizers.js can drop the space before punctuation: it must not.
  it('keeps a space before punctuation, whole and streamed', () => {
    const text = 'Hi , there . ok ?';
    const ids = idsOf(text);
    const stream = tokenizer.createStreamDecoder();
    expect(tokenizer.decode(ids)).toBe(text);
    expect(ids.map((id) => stream.push(id)).join('') + stream.flush()).toBe(text);
  });

  it('decodes no ids to no text', () => {
    expect(tokenizer.decode([])).toBe('');
  });

  // ż is the bytes C5 BC, 🙂 the bytes F0 9F 99 82: one token each.
  const bytes = (...values: number[]) => values.map((b) => FIRST_BYTE + b);
  const SPLIT = [
    ...idsOf('a'),
    ...bytes(0xc5, 0xbc),
    ...bytes(0xf0, 0x9f, 0x99, 0x82),
    ...idsOf('b'),
  ];

  it('holds a character back until its last byte', () => {
    const stream = tokenizer.createStreamDecoder();
    expect(SPLIT.map((id) => stream.push(id))).toEqual(['a', '', 'ż', '', '', '', '🙂', 'b']);
    expect(stream.flush()).toBe('');
  });

  it('flushes the bytes of a character that never ended', () => {
    const stream = tokenizer.createStreamDecoder();
    expect(stream.push(FIRST_BYTE + 0xc5)).toBe('');
    expect(stream.flush()).toBe('�');
  });

  it('stops at the end of the text, of a turn and at a tool response', () => {
    const ids = ['<eos>', '<turn|>', '<|tool_response>'].map((token) => SPECIAL.indexOf(token));
    expect(tokenizer.stopIds).toEqual(ids);
  });

  it.each([
    [
      'a tokenizer.json of another kind',
      { ...tinyTokenizerJson(512, true), model: { type: 'Unigram' } },
    ],
    ['something that is no tokenizer.json', 'tokenizer'],
  ])('throws CHECKPOINT_MISMATCH for %s', (_, json) => {
    expect(() => createGemma4Tokenizer(json)).toThrow(
      expect.objectContaining({ code: 'CHECKPOINT_MISMATCH' }),
    );
  });
});
