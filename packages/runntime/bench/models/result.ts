/** The result file of a model benchmarked against other engines: what a pull
 *  request that adds a model carries and what its report is drawn from. Pure,
 *  so the Node unit tests cover it. */

/** One number a comparison reports for each row. */
export interface BenchMetric {
  /** Key of the number in a row's `values`. */
  id: string;
  /** Column title, like `× realtime`. */
  label: string;
  /** Printed after a value, like `×` or ` ms`. */
  unit: string;
  /** Decimals a value is printed with, at most `MAX_DIGITS`. */
  digits: number;
  /** Which way a value is better. */
  better: 'higher' | 'lower';
}

/** One engine at one size and precision: its numbers and the check of its
 *  output, or why it has none. */
export type BenchRow = {
  /** Like `ruNNtime`, `transformers.js` or `ONNX Runtime`. Its version is in
   *  the result's `engines`, under this name. */
  engine: string;
  /** Like `tiny`, for a model that comes in sizes. */
  size?: string;
  /** The engine's own name for the precision of its weights, like `f16`,
   *  `int8` or `q4`. Not translated to a common name: `q4` of one engine and
   *  `int4` of another are different weights. */
  precision: string;
} & (
  | {
      /** A value for every metric of the comparison, by metric id, none
       *  below 0. */
      values: Record<string, number>;
      check: {
        /** What the output was held against and how it came out. */
        what: string;
        /** False for a row whose numbers stand for a wrong output. */
        passed: boolean;
      };
    }
  | {
      /** Why the row was not run or has no numbers to report. */
      notMeasured: string;
    }
);

/** Engines measured the same way: one clock, one set of inputs. */
export interface BenchComparison {
  /** Like `End to end, against transformers.js`. */
  title: string;
  /** The inputs, what the clock holds and each engine's settings, in words. */
  method: string;
  /** What a reader has to know about some of the rows. */
  note?: string;
  metrics: BenchMetric[];
  rows: BenchRow[];
}

/** Everything measured for one model on one machine. */
export interface BenchResult {
  /** The model family, like `whisper`: letters, digits, `-` and `_`. */
  model: string;
  /** Day of the run, `YYYY-MM-DD`. */
  date: string;
  /** The machine's chip and memory. */
  machine: string;
  /** The browser's version and the GPU that WebGPU runs on. */
  browser: string;
  /** The version measured of every engine with numbers, ruNNtime's a commit. */
  engines: Record<string, string>;
  comparisons: BenchComparison[];
}

/** The most decimals a metric may ask for. */
const MAX_DIGITS = 6;

/** What a model's name is made of: it names files and a directory. */
const MODEL_NAME = /^[\w-]+$/;

/** Whether `name` can be a result's `model`: letters, digits, `-` and `_`. */
export const isModelName = (name: string): boolean => MODEL_NAME.test(name);

export type Fields = Record<string, unknown>;

/** Whether `x` is an object and not a list. */
export const isFields = (x: unknown): x is Fields =>
  typeof x === 'object' && x !== null && !Array.isArray(x);

const isText = (x: unknown): x is string => typeof x === 'string' && x.trim() !== '';

/** The fields of `x` at `at` when it is an object with only `keys`. */
function fieldsOf(x: unknown, at: string, keys: string[], out: string[]): Fields | undefined {
  if (!isFields(x)) {
    out.push(`${at} is not an object`);
    return undefined;
  }
  for (const key of Object.keys(x)) {
    if (!keys.includes(key)) out.push(`${at}.${key} is not a field of the format`);
  }
  return x;
}

function texts(fields: Fields, at: string, keys: string[], out: string[]): void {
  for (const key of keys) {
    if (!isText(fields[key])) out.push(`${at}.${key} is not a non-empty string`);
  }
}

/** The items of a non-empty list at `at`. */
function itemsOf(x: unknown, at: string, out: string[]): unknown[] {
  if (Array.isArray(x) && x.length > 0) return x;
  out.push(`${at} is not a non-empty list`);
  return [];
}

/** Whether `x` is a day of the calendar written as `YYYY-MM-DD`. */
function isDay(x: unknown): boolean {
  if (typeof x !== 'string' || x.length !== 'YYYY-MM-DD'.length) return false;
  const day = new Date(x);
  return !Number.isNaN(day.getTime()) && day.toISOString().startsWith(x);
}

function metricProblems(x: unknown, at: string, out: string[]): void {
  const metric = fieldsOf(x, at, ['id', 'label', 'unit', 'digits', 'better'], out);
  if (!metric) return;
  texts(metric, at, ['id', 'label'], out);
  if (typeof metric.unit !== 'string') out.push(`${at}.unit is not a string`);
  const digits = Number(metric.digits);
  if (!Number.isInteger(metric.digits) || digits < 0 || digits > MAX_DIGITS) {
    out.push(`${at}.digits is not a whole number from 0 to ${MAX_DIGITS}`);
  }
  if (metric.better !== 'higher' && metric.better !== 'lower') {
    out.push(`${at}.better is not 'higher' or 'lower'`);
  }
}

function measuredProblems(row: Fields, at: string, ids: string[], out: string[]): void {
  const check = fieldsOf(row.check, `${at}.check`, ['what', 'passed'], out);
  if (check) {
    texts(check, `${at}.check`, ['what'], out);
    if (typeof check.passed !== 'boolean') out.push(`${at}.check.passed is not true or false`);
  }
  const values = fieldsOf(row.values, `${at}.values`, ids, out);
  if (!values) return;
  for (const id of ids) {
    if (!Number.isFinite(values[id]) || Number(values[id]) < 0) {
      out.push(`${at}.values.${id} is not a finite number from 0`);
    }
  }
}

/** `engines` holds the engines with a version; `ids` the comparison's metrics,
 *  absent when they have problems of their own. */
function rowProblems(
  x: unknown,
  at: string,
  engines: string[],
  ids: string[] | undefined,
  out: string[],
): void {
  const row = fieldsOf(
    x,
    at,
    ['engine', 'size', 'precision', 'values', 'check', 'notMeasured'],
    out,
  );
  if (!row) return;
  texts(row, at, ['engine', 'precision'], out);
  if ('size' in row) texts(row, at, ['size'], out);
  if ('notMeasured' in row) {
    texts(row, at, ['notMeasured'], out);
    if ('values' in row || 'check' in row) out.push(`${at} has numbers and notMeasured`);
    return;
  }
  if (isText(row.engine) && !engines.includes(row.engine)) {
    out.push(`${at}.engine has no version in result.engines`);
  }
  if (ids) measuredProblems(row, at, ids, out);
}

function comparisonProblems(x: unknown, at: string, engines: string[], out: string[]): void {
  const comparison = fieldsOf(x, at, ['title', 'method', 'note', 'metrics', 'rows'], out);
  if (!comparison) return;
  texts(comparison, at, ['title', 'method'], out);
  if ('note' in comparison) texts(comparison, at, ['note'], out);

  const before = out.length;
  const metrics = itemsOf(comparison.metrics, `${at}.metrics`, out);
  metrics.forEach((metric, i) => metricProblems(metric, `${at}.metrics[${i}]`, out));
  const ids = metrics.flatMap((metric) => (isFields(metric) && isText(metric.id) ? metric.id : []));
  if (new Set(ids).size < ids.length) out.push(`${at}.metrics repeats an id`);
  const sound = out.length === before;

  const rows = itemsOf(comparison.rows, `${at}.rows`, out);
  rows.forEach((row, i) =>
    rowProblems(row, `${at}.rows[${i}]`, engines, sound ? ids : undefined, out),
  );
  const names = rows.flatMap((row) =>
    isFields(row) ? `${row.engine} ${row.size} ${row.precision}` : [],
  );
  if (new Set(names).size < names.length) out.push(`${at}.rows repeats a row`);
}

/** What keeps `json` from being a `BenchResult`, one line per problem with
 *  the path of the field. Empty for a result that fits. */
export function benchResultProblems(json: unknown): string[] {
  const out: string[] = [];
  const result = fieldsOf(
    json,
    'result',
    ['model', 'date', 'machine', 'browser', 'engines', 'comparisons'],
    out,
  );
  if (!result) return out;
  texts(result, 'result', ['model', 'machine', 'browser'], out);
  if (isText(result.model) && !isModelName(result.model)) {
    out.push('result.model is not a name of letters, digits, - and _');
  }
  if (!isDay(result.date)) out.push('result.date is not a day as YYYY-MM-DD');
  const engines = isFields(result.engines) ? result.engines : {};
  if (!isFields(result.engines) || !Object.values(engines).every(isText)) {
    out.push('result.engines is not an object of version strings');
  }
  itemsOf(result.comparisons, 'result.comparisons', out).forEach((comparison, i) =>
    comparisonProblems(comparison, `result.comparisons[${i}]`, Object.keys(engines), out),
  );
  return out;
}

/** Whether `json` is a benchmark result with no problem. */
export const isBenchResult = (json: unknown): json is BenchResult =>
  benchResultProblems(json).length === 0;
