/** Splits a text into the pieces versorMT translates one call at a time:
 *  paragraphs at line breaks, then sentences. */

/** One piece of the source, and the text its translation is followed by. */
export interface SourceChunk {
  ids: number[];
  /** ' ' inside a paragraph, the line breaks after one, '' at the end. */
  after: string;
}

/** The sentences of `text` in `language`, each with the whitespace after it.
 *  React Native (Hermes) has no Intl.Segmenter: without it a sentence ends
 *  at `.`, `!`, `?` or `…`, in Greek also at `;`, its question mark, then
 *  any closing quotes or brackets, then whitespace. */
function splitSentences(text: string, language: string): string[] {
  if (typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function') {
    const segmenter = new Intl.Segmenter(language, { granularity: 'sentence' });
    return Array.from(segmenter.segment(text), ({ segment }) => segment);
  }
  const end = language === 'el' ? '[.!?…;\u037e]' : '[.!?…]';
  const sentence = new RegExp(`[^]*?${end}["'“”‘’»«›‹)\\]]*(?:\\s+|$)|[^]+$`, 'g');
  return text.match(sentence) ?? [];
}

/** The chunks of `text` in `language`: one per sentence, and a sentence
 *  longer than `budget` tokens cut into pieces of `budget` tokens. One
 *  sentence a call, because the beam search never repeats an n-gram within
 *  a call: given several similar sentences at once, it drops some. Line
 *  breaks between paragraphs are kept, the spaces around them dropped.
 *  `encode` gives a text's ids without <s> or </s>. Empty when no part of
 *  the text encodes to an id. */
export function splitSource(
  text: string,
  language: string,
  encode: (text: string) => number[],
  budget: number,
): SourceChunk[] {
  const chunks: SourceChunk[] = [];
  // Paragraphs at even indices, the breaks between them at odd ones.
  const parts = text.trim().split(/(\s*\n\s*)/);
  for (let p = 0; p < parts.length; p += 2) {
    const first = chunks.length;
    for (const segment of splitSentences(parts[p]!, language)) {
      const ids = encode(segment.trim());
      for (let i = 0; i < ids.length; i += budget) {
        chunks.push({ ids: ids.slice(i, i + budget), after: ' ' });
      }
    }
    // A paragraph that encodes to no ids, only characters the tokenizer
    // drops, has no chunk to carry its line breaks.
    if (chunks.length > first) {
      chunks.at(-1)!.after = (parts[p + 1] ?? '').replace(/[^\n]/g, '');
    }
  }
  const last = chunks.at(-1);
  if (last) last.after = '';
  return chunks;
}
