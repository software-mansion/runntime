import { describe, expect, it } from 'vitest';
import { formatModelAb, modelAbCases } from '../../../bench/models/ab.ts';
import type { BenchMetric, BenchResult, BenchRow } from '../../../bench/models/result.ts';

const MS: BenchMetric = { id: 'ms', label: 'Time', unit: ' ms', digits: 1, better: 'lower' };
const RATE: BenchMetric = { id: 'rate', label: 'Rate', unit: '×', digits: 2, better: 'higher' };

/** A ruNNtime row that took `ms`, at the rate that follows from it. */
const row = (ms: number, more: Partial<BenchRow> = {}): BenchRow => ({
  engine: 'ruNNtime',
  size: 'tiny',
  precision: 'f16',
  values: { ms, rate: 1000 / ms },
  check: { what: 'the text is the reference', passed: true },
  ...more,
});

/** The result of one round: `rows` under one comparison. */
const round = (...rows: BenchRow[]): BenchResult => ({
  model: 'whisper',
  date: '2026-12-15',
  machine: 'Apple M2 Pro, 32 GB',
  browser: 'Chromium 143, WebGPU on apple metal-3',
  engines: { ruNNtime: '37564006', 'transformers.js': '4.0.0' },
  comparisons: [{ title: 'End to end', method: 'Four clips.', metrics: [MS, RATE], rows }],
});

/** A round each of the times given. */
const rounds = (...times: number[]) => times.map((ms) => round(row(ms)));

describe('modelAbCases', () => {
  it.each([
    { name: 'B takes less time', a: [100, 102, 101], b: [80, 81, 82], verdict: 'faster' },
    { name: 'B takes more time', a: [100, 102, 101], b: [120, 121, 122], verdict: 'slower' },
    { name: 'the difference is under 3%', a: [100, 100, 100], b: [102, 102, 102], verdict: 'same' },
    // B's rounds are 80 to 120 around A's 100.
    {
      name: "the difference is inside a side's spread",
      a: [100, 100, 100],
      b: [80, 90, 120],
      verdict: 'same',
    },
  ])('says $verdict by either metric when $name', ({ a, b, verdict }) => {
    const cases = modelAbCases(rounds(...a), rounds(...b), 3);
    expect(cases.map((c) => [c.metric.id, c.measured?.verdict])).toEqual([
      ['ms', verdict],
      ['rate', verdict],
    ]);
  });

  it('holds the medians of the rounds, their difference and the noise', () => {
    const [time] = modelAbCases(rounds(100, 104, 96), rounds(50, 51, 49), 3);
    expect(time).toEqual({
      comparison: 'End to end',
      size: 'tiny',
      precision: 'f16',
      metric: MS,
      // A's rounds are 8% apart, more than B's 4%.
      measured: { a: 100, b: 50, delta: -0.5, noise: 0.08, verdict: 'faster' },
    });
  });

  it('compares the rows of ruNNtime alone, each by its comparison, size and precision', () => {
    // Listed first, and named like ruNNtime's first row.
    const other = row(1, { engine: 'transformers.js' });
    const q4 = row(1, { engine: 'transformers.js', precision: 'q4' });
    const result = (ms: number): BenchResult => {
      const one = round(
        other,
        row(ms),
        row(ms, { size: 'base' }),
        row(2 * ms, { precision: 'int8' }),
        q4,
      );
      const again = { ...one.comparisons[0]!, title: 'The model alone', rows: [row(ms)] };
      return { ...one, comparisons: [...one.comparisons, again] };
    };
    const cases = modelAbCases([result(100), result(100)], [result(50), result(50)], 2);
    expect(
      cases
        .filter((c) => c.metric.id === 'ms')
        .map((c) => [c.comparison, c.size, c.precision, c.measured?.a, c.measured?.b]),
    ).toEqual([
      ['End to end', 'tiny', 'f16', 100, 50],
      ['End to end', 'base', 'f16', 100, 50],
      ['End to end', 'tiny', 'int8', 200, 100],
      ['The model alone', 'tiny', 'f16', 100, 50],
    ]);
  });

  const failed = row(100, {
    notMeasured: 'failed: no such export',
    values: undefined,
    check: undefined,
  });
  const notPassed = row(100, { check: { what: 'mean WER 80%', passed: false } });
  it.each([
    {
      name: 'a round of A has no result',
      a: rounds(100),
      b: rounds(100, 100),
      note: 'did not run on A in every round',
    },
    {
      name: 'the row is not in a round of B',
      a: rounds(100, 100),
      b: [round(row(100)), round()],
      note: 'did not run on B in every round',
    },
    {
      name: 'the row is in A alone',
      a: rounds(100, 100),
      b: [],
      note: 'did not run on B in every round',
    },
    {
      name: 'the row failed on A',
      a: [round(row(100)), round(failed)],
      b: rounds(100, 100),
      note: 'A failed: no such export',
    },
    {
      name: 'the row did not pass its check on B',
      a: rounds(100, 100),
      b: [round(notPassed), round(row(100))],
      note: 'B did not pass its check: mean WER 80%',
    },
    {
      name: 'the row failed on both sides',
      a: [round(failed), round(failed)],
      b: [round(notPassed), round(notPassed)],
      note: 'A failed: no such export',
    },
  ])('has a note and no numbers when $name', ({ a, b, note }) => {
    expect(modelAbCases(a, b, 2).map((c) => [c.metric.id, c.measured, c.note])).toEqual([
      ['ms', undefined, note],
      ['rate', undefined, note],
    ]);
  });

  it.each([
    { name: 'A', a: 0, b: 5 },
    { name: 'B', a: 5, b: 0 },
  ])('has a note and no numbers for a metric that is 0 on $name alone', ({ a, b }) => {
    const errors: BenchMetric = {
      id: 'errors',
      label: 'Errors',
      unit: '',
      digits: 0,
      better: 'lower',
    };
    const result = (count: number): BenchResult => {
      const one = round(row(100, { values: { errors: count } }));
      return { ...one, comparisons: [{ ...one.comparisons[0]!, metrics: [errors] }] };
    };
    const cases = modelAbCases([result(a), result(a)], [result(b), result(b)], 2);
    expect(cases).toEqual([
      {
        comparison: 'End to end',
        size: 'tiny',
        precision: 'f16',
        metric: errors,
        note: 'is 0 on a side: no difference in percent',
      },
    ]);
  });

  it('says same for a metric that is 0 on both sides', () => {
    const zero = (): BenchResult => round(row(100, { values: { ms: 0, rate: 0 } }));
    const [time] = modelAbCases([zero(), zero()], [zero(), zero()], 2);
    expect(time!.measured).toEqual({ a: 0, b: 0, delta: 0, noise: 0.03, verdict: 'same' });
  });
});

describe('formatModelAb', () => {
  it('is a markdown row per case, at the digits and unit of its metric', () => {
    const cases = [
      ...modelAbCases(rounds(100, 104, 96), rounds(50, 51, 49), 3),
      ...modelAbCases(rounds(100), rounds(100, 100), 2).slice(0, 1),
    ];
    expect(formatModelAb(cases).split('\n')).toEqual([
      '| comparison | row | metric | A | B | Δ | noise | verdict |',
      '| --- | --- | --- | --: | --: | --: | --: | --- |',
      '| End to end | tiny f16 | Time | 100.0 ms | 50.0 ms | -50.0% | ±8.0% | faster |',
      '| End to end | tiny f16 | Rate | 10.00× | 20.00× | +100.0% | ±8.0% | faster |',
      '| End to end | tiny f16 | Time | | | | | did not run on A in every round |',
    ]);
  });

  it('keeps a `|` of a note in its cell', () => {
    const failed = row(100, { notMeasured: 'failed: a | b', values: undefined, check: undefined });
    const [time] = modelAbCases([round(failed)], [round(row(100))], 1);
    expect(formatModelAb([time!]).split('\n')[2]).toBe(
      '| End to end | tiny f16 | Time | | | | | A failed: a \\| b |',
    );
  });

  it('keeps a note of several lines in its row', () => {
    const wrong = row(100, { check: { what: 'mean WER\n  of 3 clips', passed: false } });
    const [time] = modelAbCases([round(wrong)], [round(row(100))], 1);
    expect(formatModelAb([time!]).split('\n')).toHaveLength(3);
    expect(formatModelAb([time!])).toContain('mean WER of 3 clips');
  });
});
