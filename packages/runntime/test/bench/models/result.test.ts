import { describe, expect, it } from 'vitest';
import { benchResultProblems, type BenchResult } from '../../../bench/models/result.ts';

/** A result with every field of the format: a passed row, a failed row and
 *  one that was not measured. */
const result = (): BenchResult => ({
  model: 'whisper',
  date: '2026-12-07',
  machine: 'MacBook Pro, Apple M2 Pro, 16 GB',
  browser: 'Chromium 156, WebGPU on Metal',
  engines: { ruNNtime: '37564006', 'transformers.js': '4.3.1' },
  comparisons: [
    {
      title: 'End to end, against transformers.js',
      method: '500 LibriSpeech utterances, samples in to text out.',
      note: 'The q4 export transcribes one clip as silence.',
      metrics: [
        { id: 'realtime', label: '× realtime', unit: '×', digits: 1, better: 'higher' },
        { id: 'msPerToken', label: 'ms per token', unit: ' ms', digits: 1, better: 'lower' },
      ],
      rows: [
        {
          engine: 'ruNNtime',
          size: 'tiny',
          precision: 'int8',
          values: { realtime: 72.8, msPerToken: 2.2 },
          check: { what: 'mean WER 10.1%, at most 15%', passed: true },
        },
        {
          engine: 'transformers.js',
          size: 'tiny',
          precision: 'q4',
          values: { realtime: 20.3, msPerToken: 7.1 },
          check: { what: 'mean WER 31.0%, at most 15%', passed: false },
        },
        {
          engine: 'LiteRT',
          size: 'small',
          precision: 'fp32',
          notMeasured: 'no official export of this size',
        },
      ],
    },
  ],
});

type Path = (string | number)[];

/** `result()` and the object in it that holds the last key of `path`. */
function holder(path: Path): { root: object; parent: object } {
  const root: object = result();
  let parent = root;
  for (const key of path.slice(0, -1)) {
    const next: unknown = Reflect.get(parent, key);
    if (typeof next !== 'object' || next === null) throw new Error(`nothing at ${key}`);
    parent = next;
  }
  return { root, parent };
}

/** `result()` with `value` at `path`. */
function withValue(path: Path, value: unknown): object {
  const { root, parent } = holder(path);
  Reflect.set(parent, path.at(-1)!, value);
  return root;
}

/** `result()` without the field at `path`. */
function without(path: Path): object {
  const { root, parent } = holder(path);
  Reflect.deleteProperty(parent, path.at(-1)!);
  return root;
}

const FIRST: Path = ['comparisons', 0];
const ROWS: Path = [...FIRST, 'rows'];
const METRICS: Path = [...FIRST, 'metrics'];
const first = 'result.comparisons[0]';

describe('benchResultProblems', () => {
  it('finds none in a result that uses every field', () => {
    expect(benchResultProblems(result())).toEqual([]);
  });

  it('finds none in a row without a size or a comparison without a note', () => {
    expect(benchResultProblems(without([...ROWS, 2, 'size']))).toEqual([]);
    expect(benchResultProblems(without([...FIRST, 'note']))).toEqual([]);
  });

  it.each([
    { name: 'null', json: null, want: ['result is not an object'] },
    { name: 'a list', json: [], want: ['result is not an object'] },
    {
      name: 'a field outside the format',
      json: withValue(['gpu'], 'M2 Pro'),
      want: ['result.gpu is not a field of the format'],
    },
    {
      name: 'no model',
      json: without(['model']),
      want: ['result.model is not a non-empty string'],
    },
    {
      name: 'a model that is a path',
      json: withValue(['model'], '../whisper'),
      want: ['result.model is not a name of letters, digits, - and _'],
    },
    {
      name: 'a model with a line break after it',
      json: withValue(['model'], 'whisper\n'),
      want: ['result.model is not a name of letters, digits, - and _'],
    },
    {
      name: 'a machine of spaces',
      json: withValue(['machine'], '  '),
      want: ['result.machine is not a non-empty string'],
    },
    {
      name: 'a browser that is a number',
      json: withValue(['browser'], 156),
      want: ['result.browser is not a non-empty string'],
    },
    {
      name: 'a date with a time',
      json: withValue(['date'], '2026-12-07T00:00:00.000Z'),
      want: ['result.date is not a day as YYYY-MM-DD'],
    },
    {
      name: 'a date with text before the day',
      json: withValue(['date'], 'on 2026-12-07'),
      want: ['result.date is not a day as YYYY-MM-DD'],
    },
    {
      name: 'a day the month does not have',
      json: withValue(['date'], '2026-02-30'),
      want: ['result.date is not a day as YYYY-MM-DD'],
    },
    {
      name: 'a month that does not exist',
      json: withValue(['date'], '2026-13-07'),
      want: ['result.date is not a day as YYYY-MM-DD'],
    },
    {
      name: 'an engine version that is a number',
      json: withValue(['engines', 'transformers.js'], 4),
      want: ['result.engines is not an object of version strings'],
    },
    {
      name: 'engines as a list',
      json: withValue(['engines'], ['4.3.1']),
      want: [
        'result.engines is not an object of version strings',
        `${first}.rows[0].engine has no version in result.engines`,
        `${first}.rows[1].engine has no version in result.engines`,
      ],
    },
    {
      name: 'a measured engine with no version',
      json: without(['engines', 'ruNNtime']),
      want: [`${first}.rows[0].engine has no version in result.engines`],
    },
    {
      name: 'no comparisons',
      json: withValue(['comparisons'], []),
      want: ['result.comparisons is not a non-empty list'],
    },
    {
      name: 'a comparison that is null',
      json: withValue(FIRST, null),
      want: [`${first} is not an object`],
    },
    {
      name: 'a comparison field outside the format',
      json: withValue([...FIRST, 'chart'], 'bars'),
      want: [`${first}.chart is not a field of the format`],
    },
    {
      name: 'no method',
      json: without([...FIRST, 'method']),
      want: [`${first}.method is not a non-empty string`],
    },
    {
      name: 'an empty note',
      json: withValue([...FIRST, 'note'], ''),
      want: [`${first}.note is not a non-empty string`],
    },
    {
      name: 'no metrics',
      json: withValue(METRICS, []),
      want: [`${first}.metrics is not a non-empty list`],
    },
    {
      name: 'metrics that are not objects',
      json: withValue(METRICS, [null, null]),
      want: [`${first}.metrics[0] is not an object`, `${first}.metrics[1] is not an object`],
    },
    {
      name: 'a metric field outside the format',
      json: withValue([...METRICS, 0, 'axis'], 'log'),
      want: [`${first}.metrics[0].axis is not a field of the format`],
    },
    {
      name: 'a metric with no label',
      json: without([...METRICS, 0, 'label']),
      want: [`${first}.metrics[0].label is not a non-empty string`],
    },
    {
      name: 'a unit that is not a string',
      json: withValue([...METRICS, 0, 'unit'], 1),
      want: [`${first}.metrics[0].unit is not a string`],
    },
    {
      name: 'digits that are not whole',
      json: withValue([...METRICS, 0, 'digits'], 1.5),
      want: [`${first}.metrics[0].digits is not a whole number from 0 to 6`],
    },
    {
      name: 'negative digits',
      json: withValue([...METRICS, 0, 'digits'], -1),
      want: [`${first}.metrics[0].digits is not a whole number from 0 to 6`],
    },
    {
      name: 'more digits than a value is printed with',
      json: withValue([...METRICS, 0, 'digits'], 7),
      want: [`${first}.metrics[0].digits is not a whole number from 0 to 6`],
    },
    {
      name: 'a value below 0',
      json: withValue([...ROWS, 0, 'values', 'realtime'], -0.5),
      want: [`${first}.rows[0].values.realtime is not a finite number from 0`],
    },
    {
      name: 'a metric that says neither higher nor lower',
      json: withValue([...METRICS, 1, 'better'], 'faster'),
      want: [`${first}.metrics[1].better is not 'higher' or 'lower'`],
    },
    {
      name: 'two metrics with one id',
      json: withValue([...METRICS, 1, 'id'], 'realtime'),
      want: [`${first}.metrics repeats an id`],
    },
    {
      name: 'no rows',
      json: withValue(ROWS, []),
      want: [`${first}.rows is not a non-empty list`],
    },
    {
      name: 'a row that is null',
      json: withValue([...ROWS, 2], null),
      want: [`${first}.rows[2] is not an object`],
    },
    {
      name: 'a row field outside the format',
      json: withValue([...ROWS, 2, 'model'], 'small'),
      want: [`${first}.rows[2].model is not a field of the format`],
    },
    {
      name: 'a row with no precision',
      json: without([...ROWS, 2, 'precision']),
      want: [`${first}.rows[2].precision is not a non-empty string`],
    },
    {
      name: 'an empty size',
      json: withValue([...ROWS, 2, 'size'], ''),
      want: [`${first}.rows[2].size is not a non-empty string`],
    },
    {
      name: 'the same engine, size and precision twice',
      json: withValue([...ROWS, 1], result().comparisons[0]!.rows[0]),
      want: [`${first}.rows repeats a row`],
    },
    {
      name: 'a value of a metric the comparison does not have',
      json: withValue([...ROWS, 1, 'values', 'fps'], 3),
      want: [`${first}.rows[1].values.fps is not a field of the format`],
    },
    {
      name: 'a metric the row has no value for',
      json: without([...ROWS, 1, 'values', 'msPerToken']),
      want: [`${first}.rows[1].values.msPerToken is not a finite number from 0`],
    },
    {
      // A JSON file holds 1e999, which parses to Infinity.
      name: 'a value past the largest number',
      json: withValue([...ROWS, 0, 'values', 'realtime'], Infinity),
      want: [`${first}.rows[0].values.realtime is not a finite number from 0`],
    },
    {
      name: 'a value that is a string',
      json: withValue([...ROWS, 0, 'values', 'realtime'], '72.8'),
      want: [`${first}.rows[0].values.realtime is not a finite number from 0`],
    },
    {
      // `values.constructor` is Object.prototype's when the row has none.
      name: 'a metric named like a method of every object, with no value',
      json: withValue([...METRICS, 1, 'id'], 'constructor'),
      want: [
        `${first}.rows[0].values.msPerToken is not a field of the format`,
        `${first}.rows[0].values.constructor is not a finite number from 0`,
        `${first}.rows[1].values.msPerToken is not a field of the format`,
        `${first}.rows[1].values.constructor is not a finite number from 0`,
      ],
    },
    {
      name: 'a measured row with no output check',
      json: without([...ROWS, 0, 'check']),
      want: [`${first}.rows[0].check is not an object`],
    },
    {
      name: 'a check that does not say what it held the output against',
      json: withValue([...ROWS, 0, 'check', 'what'], ''),
      want: [`${first}.rows[0].check.what is not a non-empty string`],
    },
    {
      name: 'a check with no outcome',
      json: without([...ROWS, 1, 'check', 'passed']),
      want: [`${first}.rows[1].check.passed is not true or false`],
    },
    {
      name: 'a row with neither numbers nor a reason',
      json: without([...ROWS, 2, 'notMeasured']),
      want: [
        `${first}.rows[2].engine has no version in result.engines`,
        `${first}.rows[2].check is not an object`,
        `${first}.rows[2].values is not an object`,
      ],
    },
    {
      name: 'an empty reason',
      json: withValue([...ROWS, 2, 'notMeasured'], ''),
      want: [`${first}.rows[2].notMeasured is not a non-empty string`],
    },
    {
      name: 'a row with numbers and a reason',
      json: withValue([...ROWS, 0, 'notMeasured'], 'wrong text'),
      want: [`${first}.rows[0] has numbers and notMeasured`],
    },
    {
      name: 'a row with values and a reason',
      json: withValue([...ROWS, 2, 'values'], { realtime: 9.9, msPerToken: 20.3 }),
      want: [`${first}.rows[2] has numbers and notMeasured`],
    },
    {
      name: 'a row with a check and a reason',
      json: withValue([...ROWS, 2, 'check'], { what: 'WER', passed: true }),
      want: [`${first}.rows[2] has numbers and notMeasured`],
    },
  ])('$name', ({ json, want }) => {
    expect(benchResultProblems(json)).toEqual(want);
  });
});
