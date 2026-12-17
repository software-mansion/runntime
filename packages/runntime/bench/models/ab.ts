/** The numbers side of the model A/B: ruNNtime's rows of a model benchmark
 *  run on `src` of the commit the checkout left the base ref at (A) and on
 *  this checkout's (B), a result file per round and side. Pure, so the Node
 *  unit tests cover it. */
import { compare, formatPercent, markdownRow, MIN_NOISE, type Verdict } from '../stats.ts';
import type { BenchMetric, BenchResult, BenchRow } from './result.ts';

/** One metric of one ruNNtime row, on both sides. */
export interface ModelAbCase {
  /** The title of the row's comparison. */
  comparison: string;
  size?: string;
  precision: string;
  metric: BenchMetric;
  /** Absent with a `note`. */
  measured?: {
    /** The median over A's rounds, and over B's. */
    a: number;
    b: number;
    /** (B − A) / A. */
    delta: number;
    /** The |delta| a real change has to exceed. */
    noise: number;
    /** `faster` when B is the better one by the metric. */
    verdict: Verdict;
  };
  /** Why the case has no numbers: the row did not run, failed or did not
   *  pass its check on a side, or the metric is 0 on one side alone. */
  note?: string;
}

type Measured = Extract<BenchRow, { values: unknown }>;

/** What tells the rows of one side's rounds apart. */
const keyOf = (title: string, { size, precision }: BenchRow) =>
  JSON.stringify([title, size, precision]);

/** The row of each of one side's rounds, or why the side has no numbers. */
function sideRows(
  results: BenchResult[],
  rounds: number,
  key: string,
  side: string,
): Measured[] | string {
  // A round with no result file: its run stopped before any row.
  if (results.length < rounds) return `did not run on ${side} in every round`;
  const rows: Measured[] = [];
  for (const result of results) {
    const row = result.comparisons
      .flatMap((c) => c.rows.map((r) => [keyOf(c.title, r), r] as const))
      .find(([k, r]) => k === key && r.engine === 'ruNNtime')?.[1];
    if (!row) return `did not run on ${side} in every round`;
    if ('notMeasured' in row) return `${side} ${row.notMeasured}`;
    if (!row.check.passed) return `${side} did not pass its check: ${row.check.what}`;
    rows.push(row);
  }
  return rows;
}

/** A case per metric of every ruNNtime row in `a` or `b`, the results of one
 *  model's `rounds` on each side. A difference counts only past both sides'
 *  spread over their rounds, at least `MIN_NOISE`. */
export function modelAbCases(a: BenchResult[], b: BenchResult[], rounds: number): ModelAbCase[] {
  const cases: ModelAbCase[] = [];
  const seen = new Set<string>();
  for (const { title, metrics, rows } of [...b, ...a].flatMap((result) => result.comparisons)) {
    for (const row of rows) {
      const key = keyOf(title, row);
      if (row.engine !== 'ruNNtime' || seen.has(key)) continue;
      seen.add(key);
      const aRows = sideRows(a, rounds, key, 'A');
      const bRows = sideRows(b, rounds, key, 'B');
      for (const metric of metrics) {
        const name = { comparison: title, size: row.size, precision: row.precision, metric };
        if (typeof aRows === 'string') {
          cases.push({ ...name, note: aRows });
          continue;
        }
        if (typeof bRows === 'string') {
          cases.push({ ...name, note: bRows });
          continue;
        }
        const valuesOf = (side: Measured[]) => side.map((r) => r.values[metric.id]!);
        const { aUs, bUs, delta, noise, verdict } = compare(valuesOf(aRows), valuesOf(bRows));
        if (aUs === 0 && bUs === 0) {
          const same = { a: 0, b: 0, delta: 0, noise: MIN_NOISE, verdict: 'same' } as const;
          cases.push({ ...name, measured: same });
          continue;
        }
        if (!Number.isFinite(delta) || !Number.isFinite(noise)) {
          cases.push({ ...name, note: 'is 0 on a side: no difference in percent' });
          continue;
        }
        // compare() takes the lower number for the faster one.
        const flipped = verdict === 'faster' ? 'slower' : verdict === 'slower' ? 'faster' : 'same';
        cases.push({
          ...name,
          measured: {
            a: aUs,
            b: bUs,
            delta,
            noise,
            verdict: metric.better === 'higher' ? flipped : verdict,
          },
        });
      }
    }
  }
  return cases;
}

/** The cases as a markdown table for the pull request, a row each. */
export function formatModelAb(cases: readonly ModelAbCase[]): string {
  const rows = cases.map(({ comparison, size, precision, metric, measured, note }) => {
    const value = (x: number) => `${x.toFixed(metric.digits)}${metric.unit}`;
    return [
      comparison,
      [size, precision].filter(Boolean).join(' '),
      metric.label,
      ...(measured
        ? [
            value(measured.a),
            value(measured.b),
            formatPercent(measured.delta),
            `±${(measured.noise * 100).toFixed(1)}%`,
            measured.verdict,
          ]
        : ['', '', '', '', note ?? '']),
    ];
  });
  return [
    ['comparison', 'row', 'metric', 'A', 'B', 'Δ', 'noise', 'verdict'],
    ['---', '---', '---', '--:', '--:', '--:', '--:', '---'],
    ...rows,
    // A `|` of a title or an error would end its cell, a new line its row.
  ]
    .map((cells) =>
      markdownRow(cells.map((cell) => cell.replaceAll('|', '\\|').replaceAll(/\s*\n\s*/g, ' '))),
    )
    .join('\n');
}
