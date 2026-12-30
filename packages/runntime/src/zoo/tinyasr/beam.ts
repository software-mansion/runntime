/** Beam search over a transducer's output, on the CPU, icefall's
 *  modified_beam_search as TinyASR's reference runs it. Every frame, each
 *  hypothesis continues with the blank, which leaves its text alone, or with
 *  one token. The best few by total log-probability stay, and two that spell
 *  the same tokens become one with their probabilities added.
 *
 *  What a hypothesis needs from the model at a frame depends on its last two
 *  tokens alone. searchTransducer() asks for it in few large batches: a draft
 *  search runs ahead to the end of the clip, on the scores another context
 *  got at a frame where its own are missing, and everything it missed is one
 *  batch. The search itself only ever reads the scores of its own contexts,
 *  so a wrong draft costs a batch and changes no result. */

import { BLANK } from './config.ts';

/** The likeliest tokens after one context at one frame, best first, and their
 *  log-probabilities. */
export interface TokenScores {
  tokens: number[];
  logps: number[];
}

/** The last token of a text and the text before it. One text is one object,
 *  so hypotheses that spell the same tokens hold the same one. */
interface Text {
  token: number;
  before: Text | undefined;
  longer: Map<number, Text>;
}

interface Hypothesis {
  text: Text;
  logp: number;
}

/** ln(eᵃ + eᵇ). */
function logAdd(a: number, b: number): number {
  return Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
}

/** The two tokens before a frame, blanks before the first: what the decoder
 *  reads. */
export type Context = readonly [number, number];

export class TransducerBeamSearch {
  private hypotheses: Hypothesis[] = [
    { text: { token: BLANK, before: undefined, longer: new Map() }, logp: 0 },
  ];

  /** Keeps the `width` best hypotheses. */
  constructor(private readonly width: number) {}

  /** A search that goes on from here and leaves this one as it is. */
  fork(): TransducerBeamSearch {
    const copy = new TransducerBeamSearch(this.width);
    copy.hypotheses = this.hypotheses;
    return copy;
  }

  /** The context of each hypothesis at this frame. */
  get contexts(): Context[] {
    return this.hypotheses.map(({ text }) => [text.before?.token ?? BLANK, text.token]);
  }

  /** Moves one frame on. `scores[h]` holds the best tokens after hypothesis
   *  h, `width` of them or all that are possible. */
  advance(scores: readonly TokenScores[]): void {
    // The best continuations so far, best first.
    const best: { logp: number; text: Text; token: number }[] = [];
    for (const [h, { tokens, logps }] of scores.entries()) {
      const { text, logp: before } = this.hypotheses[h]!;
      for (const [i, token] of tokens.entries()) {
        const logp = before + logps[i]!;
        // The rest of the row is no better.
        if (best.length === this.width && logp <= best[best.length - 1]!.logp) break;
        const at = best.findIndex((b) => logp > b.logp);
        best.splice(at < 0 ? best.length : at, 0, { logp, text, token });
        if (best.length > this.width) best.pop();
      }
    }
    const merged = new Map<Text, Hypothesis>();
    for (const { logp, text: before, token } of best) {
      let text = before;
      if (token !== BLANK) {
        text = before.longer.get(token) ?? { token, before, longer: new Map() };
        before.longer.set(token, text);
      }
      const same = merged.get(text);
      merged.set(text, { text, logp: same ? logAdd(same.logp, logp) : logp });
    }
    this.hypotheses = [...merged.values()];
  }

  /** The most likely hypothesis: its tokens and its log-probability. */
  result(): { ids: number[]; logp: number } {
    const { text, logp } = this.hypotheses.reduce((a, b) => (b.logp > a.logp ? b : a));
    const ids: number[] = [];
    for (let t = text; t.before; t = t.before) ids.push(t.token);
    return { ids: ids.reverse(), logp };
  }
}

/** Scores asked of the model: the tokens after `context` at `frame`. */
export interface ScoreRequest {
  frame: number;
  context: Context;
}

/** What the draft reads for a context `scores` lacks: the newest scores after
 *  the same last token, or else the newest. */
function closest(scores: ReadonlyMap<string, TokenScores>, [, last]: Context): TokenScores {
  const newest = [...scores].reverse();
  const [, found] = newest.find(([key]) => key.endsWith(`,${last}`)) ?? newest[0]!;
  return found;
}

/** Runs the search over `frames` frames. `score` gives the best tokens
 *  for each request, in order. */
export async function searchTransducer(
  frames: number,
  width: number,
  score: (requests: readonly ScoreRequest[]) => Promise<TokenScores[]>,
): Promise<{ ids: number[]; logp: number; batches: number }> {
  /** By frame, then by context, in the order they came. */
  const known = Array.from({ length: frames }, () => new Map<string, TokenScores>());
  const fetch = async (requests: readonly ScoreRequest[]) => {
    const scores = await score(requests);
    for (const [i, { frame, context }] of requests.entries()) {
      known[frame]!.set(context.join(), scores[i]!);
    }
  };
  const start: Context = [BLANK, BLANK];
  const beam = new TransducerBeamSearch(width);
  let batches = 0;
  let requests = known.map((_, frame): ScoreRequest => ({ frame, context: start }));
  let frame = 0;
  while (frame < frames) {
    await fetch(requests);
    batches++;
    // As far as the scores reach, and the draft from there to the end.
    requests = [];
    let search = beam;
    for (let at = frame; at < frames; at++) {
      const here = known[at]!;
      const { contexts } = search;
      const own = contexts.map((context) => here.get(context.join()));
      const missing = new Map(
        contexts.filter((_, h) => !own[h]).map((context) => [context.join(), context]),
      );
      if (missing.size > 0) {
        if (search === beam) search = beam.fork();
        for (const context of missing.values()) requests.push({ frame: at, context });
      }
      if (search === beam) frame = at + 1;
      search.advance(own.map((scores, h) => scores ?? closest(here, contexts[h]!)));
    }
  }
  return { ...beam.result(), batches };
}
