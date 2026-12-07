/** Splits a text into the pieces versorMT translates one call at a time:
 *  paragraphs at line breaks, then sentences. */

/** One piece of the source, and the text its translation is followed by. */
export interface SourceChunk {
  ids: number[];
  /** ' ' inside a paragraph, the line breaks after one, '' at the end. */
  after: string;
}

/** The chunks of `text` in `language`: one per sentence, and a sentence
 *  longer than `budget` tokens cut into pieces of `budget` tokens. One
 *  sentence a call, because the beam search never repeats an n-gram within
 *  a call: given several similar sentences at once, it drops some. Line
 *  breaks between paragraphs are kept, the spaces around them dropped.
 *  `encode` gives a text's ids without <s> or </s>. */
export function splitSource(
  text: string,
  language: string,
  encode: (text: string) => number[],
  budget: number,
): SourceChunk[] {
  const segmenter = new Intl.Segmenter(language, { granularity: 'sentence' });
  const chunks: SourceChunk[] = [];
  // Paragraphs at even indices, the breaks between them at odd ones.
  const parts = text.trim().split(/(\s*\n\s*)/);
  for (let p = 0; p < parts.length; p += 2) {
    for (const { segment } of segmenter.segment(parts[p]!)) {
      const ids = encode(segment.trim());
      for (let i = 0; i < ids.length; i += budget) {
        chunks.push({ ids: ids.slice(i, i + budget), after: ' ' });
      }
    }
    chunks.at(-1)!.after = (parts[p + 1] ?? '').replace(/[^\n]/g, '');
  }
  return chunks;
}
