/** Beam search over one sentence, on the CPU, as versorMT's reference runs
 *  it: each step keeps the `beam` best partial translations by total
 *  log-probability. A token that would repeat an n-gram of the same
 *  translation is banned, and <unk> is never written. The best finished one
 *  wins under the length penalty ((5 + length) / 6) ** alpha. */

import type { VersorMTConfig } from './config.ts';

/** A next token and its log-probability. */
export interface Candidate {
  token: number;
  logp: number;
}

export class BeamSearch {
  /** Each beam's tokens so far, <s> first. */
  rows: number[][];
  private scores: number[];
  private done: boolean[];
  private readonly k: number;

  constructor(private readonly cfg: VersorMTConfig) {
    this.k = cfg.beam;
    this.rows = Array.from({ length: this.k }, () => [cfg.bos]);
    // The beams start identical: keep one.
    this.scores = Array.from({ length: this.k }, (_, b) => (b === 0 ? 0 : -Infinity));
    this.done = Array.from({ length: this.k }, () => false);
  }

  /** Each beam's last token, the next step's input. */
  get tokens(): number[] {
    return this.rows.map((row) => row[row.length - 1]!);
  }

  get finished(): boolean {
    return this.done.every(Boolean);
  }

  /** Keeps the best k continuations of one step. `top(r, banned)` gives
   *  beam r's k most likely next tokens outside `banned`, with their
   *  log-probabilities. Returns pick: new beam b continues old beam pick[b]. */
  advance(top: (r: number, banned: ReadonlySet<number>) => Candidate[]): number[] {
    const { k, cfg } = this;
    const candidates: { score: number; parent: number; token: number }[] = [];
    for (let r = 0; r < k; r++) {
      if (this.done[r]) {
        // A finished beam continues only with </s>, at no cost.
        candidates.push({ score: this.scores[r]!, parent: r, token: cfg.eos });
        continue;
      }
      for (const { token, logp } of top(r, this.bannedAt(r))) {
        candidates.push({ score: this.scores[r]! + logp, parent: r, token });
      }
    }
    // Stable sort: on a tie the earlier beam and the earlier token win.
    const best = candidates
      .map((c, i) => ({ ...c, i }))
      .sort((a, b) => b.score - a.score || a.i - b.i)
      .slice(0, k);
    this.rows = best.map((c) => [...this.rows[c.parent]!, c.token]);
    this.done = best.map((c) => this.done[c.parent]! || c.token === cfg.eos);
    this.scores = best.map((c) => c.score);
    return best.map((c) => c.parent);
  }

  /** The tokens of the best translation, without <s> and </s>. */
  result(): number[] {
    const { eos, lengthPenaltyAlpha: alpha } = this.cfg;
    let bestIdx = 0;
    let bestScore = -Infinity;
    this.rows.forEach((row, b) => {
      const end = row.indexOf(eos);
      const length = end >= 0 ? end : row.length;
      const s = this.scores[b]! / ((5 + length) / 6) ** alpha;
      if (s > bestScore) {
        bestScore = s;
        bestIdx = b;
      }
    });
    const row = this.rows[bestIdx]!;
    const end = row.indexOf(eos);
    return row.slice(1, end >= 0 ? end : row.length);
  }

  /** Beam r's banned next tokens: <unk>, and every token t where the last
   *  n − 1 tokens of the beam occurred before followed by t. */
  bannedAt(r: number): Set<number> {
    const row = this.rows[r]!;
    const n = this.cfg.noRepeatNgram;
    const out = new Set([this.cfg.unk]);
    if (row.length < n) return out;
    const m = n - 1;
    const tail = row.slice(row.length - m);
    for (let i = 0; i + n <= row.length; i++) {
      let same = true;
      for (let j = 0; j < m && same; j++) same = row[i + j] === tail[j];
      if (same) out.add(row[i + m]!);
    }
    return out;
  }
}

/** The k most likely tokens of one beam outside `banned`, from the top k of
 *  every block of its logits: `flatIds` (indices into all beams' logits,
 *  this beam's starting at rowStart) and their logits `values`, block by
 *  block. bestLogp is the log-probability of the beam's best token.
 *
 *  Undefined when a block's dropped tokens could belong in the result: the
 *  block lost a candidate to `banned` and its kth candidate ties or beats
 *  the result's last. The caller then ranks the whole row. */
export function topFromBlocks(
  flatIds: Float32Array,
  values: Float32Array,
  bestLogp: number,
  rowStart: number,
  k: number,
  banned: ReadonlySet<number>,
): Candidate[] | undefined {
  let max = -Infinity;
  for (const v of values) if (v > max) max = v;
  const lse = max - bestLogp;
  const order = Array.from(values.keys()).sort(
    (a, b) => values[b]! - values[a]! || flatIds[a]! - flatIds[b]!,
  );
  const out: Candidate[] = [];
  for (const i of order) {
    const token = flatIds[i]! - rowStart;
    if (banned.has(token)) continue;
    out.push({ token, logp: values[i]! - lse });
    if (out.length === k) break;
  }
  const last = out[k - 1];
  if (!last) return undefined;
  for (let start = 0; start < values.length; start += k) {
    const lostOne = flatIds.subarray(start, start + k).some((id) => banned.has(id - rowStart));
    if (lostOne && values[start + k - 1]! - lse >= last.logp) return undefined;
  }
  return out;
}

/** The k most likely tokens of one row of logits outside `banned`. */
export function topFromLogits(
  row: Float32Array,
  k: number,
  banned: ReadonlySet<number>,
): Candidate[] {
  const lse = logSumExp(row);
  return topTokens(row, k, banned).map((token) => ({ token, logp: row[token]! - lse }));
}

function logSumExp(xs: Float32Array): number {
  let max = -Infinity;
  for (const x of xs) if (x > max) max = x;
  let sum = 0;
  for (const x of xs) sum += Math.exp(x - max);
  return max + Math.log(sum);
}

/** The k largest entries of xs outside `banned`, largest first; the lower
 *  index on a tie. */
function topTokens(xs: Float32Array, k: number, banned: ReadonlySet<number>): number[] {
  const top: number[] = [];
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i]!;
    if (top.length === k && x <= xs[top[k - 1]!]!) continue;
    if (banned.has(i)) continue;
    let at = Math.min(top.length, k - 1);
    if (top.length < k) top.push(i);
    while (at > 0 && x > xs[top[at - 1]!]!) {
      top[at] = top[at - 1]!;
      at--;
    }
    top[at] = i;
  }
  return top;
}
