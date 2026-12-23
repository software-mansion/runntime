/** Gemma 4 tokenizer: text to ids and back, and the model's chat template
 *  for text turns. tokenizers.js runs the Hub's tokenizer.json. */

import { Tokenizer } from '@huggingface/tokenizers';
import { checkpointMismatch } from '../errors.ts';

/** One turn of a conversation. */
export interface Gemma4Message {
  /** Who wrote it: `system` for instructions, `user`, or `assistant` for
   *  an earlier answer of the model. */
  role: 'system' | 'user' | 'assistant';
  /** Its text. */
  content: string;
}

/** The tokenizer of a Gemma 4 checkpoint. */
export interface Gemma4Tokenizer {
  /** Text to ids. The template's markers (`<bos>`, `<|turn>`, ...) in the
   *  text become their single ids; nothing is added. */
  encode(text: string): number[];
  /** Ids to text, without the special tokens. */
  decode(ids: readonly number[]): string;
  /** Ids one at a time to the text each completes. A character split over
   *  tokens waits for its last one. `flush` gives what is left. */
  createStreamDecoder(): { push(id: number): string; flush(): string };
  /** The ids that end an answer: `<eos>`, the end of a turn and the start
   *  of a tool response. */
  readonly stopIds: readonly number[];
}

const isBpeTokenizerJson = (json: unknown): json is object =>
  typeof json === 'object' &&
  json !== null &&
  'model' in json &&
  typeof json.model === 'object' &&
  json.model !== null &&
  'type' in json.model &&
  json.model.type === 'BPE';

/** An earlier answer without its thinking, as the template's strip_thinking
 *  leaves it: each `<|channel>` to the next `<channel|>` is dropped, and so
 *  is a `<channel|>` on its own. */
const withoutThinking = (text: string): string =>
  text
    .split('<channel|>')
    .map((part) => part.split('<|channel>')[0]!)
    .join('');

/** A conversation as the model's chat template writes it with thinking off,
 *  ending in an open model turn. Each content is trimmed, an assistant's
 *  after its thinking is dropped. A leading system message is the system
 *  turn. */
export function formatGemma4Chat(messages: readonly Gemma4Message[]): string {
  let out = '<bos>';
  for (const { role, content } of messages) {
    const text = role === 'assistant' ? withoutThinking(content) : content;
    out += `<|turn>${role === 'assistant' ? 'model' : role}\n${text.trim()}<turn|>\n`;
  }
  return `${out}<|turn>model\n`;
}

/** Builds the tokenizer from the checkpoint's tokenizer.json. Throws
 *  CHECKPOINT_MISMATCH for any other file. */
export function createGemma4Tokenizer(json: unknown): Gemma4Tokenizer {
  const bad = (why: string) => checkpointMismatch('gemma4 tokenizer', why);
  if (!isBpeTokenizerJson(json)) throw bad('expected a BPE tokenizer.json');
  const tokenizer = new Tokenizer(json, {});
  const idOf = (token: string): number => {
    const id = tokenizer.token_to_id(token);
    if (id === undefined) throw bad(`vocab has no ${token}`);
    return id;
  };
  // tokenizers.js refuses an empty list.
  const decode = (ids: readonly number[]) =>
    ids.length === 0
      ? ''
      : tokenizer.decode([...ids], {
          skip_special_tokens: true,
          clean_up_tokenization_spaces: false,
        });
  return {
    encode: (text) => tokenizer.encode(text, { add_special_tokens: false }).ids,
    decode,
    createStreamDecoder() {
      let ids: number[] = [];
      // Where the window decoded each time starts, and the end of what was
      // given out already.
      let from = 0;
      let given = 0;
      const tail = (): string => {
        const before = decode(ids.slice(from, given));
        const text = decode(ids.slice(from));
        return text.length > before.length ? text.slice(before.length) : '';
      };
      return {
        push(id) {
          ids.push(id);
          const out = tail();
          // U+FFFD at the end: a character still split over tokens.
          if (out === '' || out.endsWith('�')) return '';
          from = given;
          given = ids.length;
          return out;
        },
        flush() {
          const out = tail();
          ids = [];
          from = given = 0;
          return out;
        },
      };
    },
    stopIds: [idOf('<eos>'), idOf('<turn|>'), idOf('<|tool_response>')],
  };
}
