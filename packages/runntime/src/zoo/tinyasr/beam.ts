/** Beam search over a transducer's output, on the CPU, icefall's
 *  modified_beam_search as TinyASR's reference runs it. Every frame, each
 *  hypothesis continues with the blank, which leaves its text alone, or with
 *  one token. The best few by total log-probability stay, and two that spell
 *  the same tokens become one with their probabilities added. */

import { BLANK } from './config.ts';
import { CONTEXT_SIZE } from './model.ts';

interface Hypothesis {
  tokens: readonly number[];
  logp: number;
}

/** ln(eᵃ + eᵇ). */
function logAdd(a: number, b: number): number {
  return Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
}

/** ln Σ eˣ over `row`. */
function logSumExp(row: Float32Array): number {
  let max = -Infinity;
  for (let i = 0; i < row.length; i++) if (row[i]! > max) max = row[i]!;
  let sum = 0;
  for (let i = 0; i < row.length; i++) sum += Math.exp(row[i]! - max);
  return max + Math.log(sum);
}

export class TransducerBeamSearch {
  private hypotheses: Hypothesis[] = [{ tokens: [], logp: 0 }];

  /** Keeps the `width` best hypotheses. `tokenIds` gives the token of each
   *  column of the logits. */
  constructor(
    private readonly width: number,
    private readonly tokenIds: readonly number[],
  ) {}

  /** The last tokens of each hypothesis, blanks before its first: the
   *  decoder's input at this frame. */
  get contexts(): number[][] {
    return this.hypotheses.map(({ tokens }) => {
      const last = tokens.slice(-CONTEXT_SIZE);
      return [...Array<number>(CONTEXT_SIZE - last.length).fill(BLANK), ...last];
    });
  }

  /** Moves one frame on. `logits[h]` holds the logits of hypothesis h. */
  advance(logits: readonly Float32Array[]): void {
    // The best continuations so far, best first.
    const best: { logp: number; parent: number; column: number }[] = [];
    for (const [parent, row] of logits.entries()) {
      const base = this.hypotheses[parent]!.logp - logSumExp(row);
      for (let column = 0; column < row.length; column++) {
        const logp = base + row[column]!;
        if (best.length === this.width && logp <= best[best.length - 1]!.logp) continue;
        const at = best.findIndex((b) => logp > b.logp);
        best.splice(at < 0 ? best.length : at, 0, { logp, parent, column });
        if (best.length > this.width) best.pop();
      }
    }
    const merged = new Map<string, Hypothesis>();
    for (const { logp, parent, column } of best) {
      const token = this.tokenIds[column]!;
      const { tokens: before } = this.hypotheses[parent]!;
      const tokens = token === BLANK ? before : [...before, token];
      const key = tokens.join();
      const same = merged.get(key);
      merged.set(key, { tokens, logp: same ? logAdd(same.logp, logp) : logp });
    }
    this.hypotheses = [...merged.values()];
  }

  /** The most likely hypothesis: its tokens and its log-probability. */
  result(): { ids: number[]; logp: number } {
    const { tokens, logp } = this.hypotheses.reduce((a, b) => (b.logp > a.logp ? b : a));
    return { ids: [...tokens], logp };
  }
}
