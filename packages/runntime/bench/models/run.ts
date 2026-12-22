/** The loop of a model benchmark: one engine loaded at a time, one untimed
 *  pass over the inputs, then the timed ones. Pure, so the Node unit tests
 *  cover it. */
import {
  benchResultProblems,
  type BenchComparison,
  type BenchMetric,
  type BenchRow,
} from './result.ts';

/** One engine at one size and precision, as the benchmark of a model writes
 *  it. */
export interface BenchAdapter<In, Out> {
  /** Like `ruNNtime`, `transformers.js` or `ONNX Runtime`. Its version is in
   *  the `engines` given to `modelBench`, under this name. ruNNtime's is the
   *  commit of this checkout. */
  engine: string;
  /** Like `tiny`, for a model that comes in sizes. */
  size?: string;
  /** The engine's own name for the precision of its weights, like `f16`,
   *  `int8` or `q4`. Not translated to a common name: `q4` of one engine and
   *  `int4` of another are different weights. */
  precision: string;
  /** Loads the model. Not timed. */
  load(): Promise<void>;
  /** Runs one input. The output carries what the check reads and any time
   *  the engine clocks itself. */
  run(input: In): Promise<Out>;
  /** Frees what `load` made. Also runs after a `load` that threw part of the
   *  way, and a second time after one that outlived its limit. */
  dispose(): Promise<void>;
}

/** One timed run. */
export interface BenchSample<In, Out> {
  input: In;
  output: Out;
  /** Wall-clock ms of the call, from the page's `performance.now()` and as
   *  coarse as the browser makes it. */
  ms: number;
}

/** What the adapters of one comparison share: the inputs, how often they
 *  run, and how a row's numbers and check come out of its runs. */
export interface ComparisonSpec<In, Out> {
  /** Like `End to end, against transformers.js`. */
  title: string;
  /** The inputs, what the clock holds and each engine's settings, in words. */
  method: string;
  metrics: BenchMetric[];
  inputs: In[];
  /** Timed passes over the inputs, after the untimed one. */
  passes: number;
  /** A value for every metric, by metric id: a median or a sum over the
   *  samples, at full precision. */
  values(samples: BenchSample<In, Out>[]): Record<string, number>;
  /** Says whether the outputs of the timed runs are right, for any engine:
   *  the time of a wrong output compares with nothing. The parity tests
   *  hold ruNNtime alone against the released model, on inputs of their
   *  own. */
  check(samples: BenchSample<In, Out>[]): { what: string; passed: boolean };
}

/** How long an adapter may take before it is given up on. */
export interface BenchLimits {
  /** Most ms for the load and all the passes. */
  adapterMs: number;
  /** Most ms for `dispose`. */
  disposeMs: number;
}

/** `work`, or a throw once it has taken `limitMs`. */
function withDeadline<T>(work: Promise<T>, limitMs: number, what: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  const deadline = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${what} took over ${limitMs} ms`)), limitMs);
  });
  return Promise.race([work, deadline]).finally(() => clearTimeout(timer));
}

/** Loads `adapter`, runs every input once untimed, then `passes` times timed,
 *  and frees the adapter. Throws what `load`, a run or `dispose` threw, or
 *  once one of them has outlived its limit: a call that never settles would
 *  hold the rows after it. No run starts after a throw, and an adapter that
 *  was not freed is no row: it would sit on the GPU under the next one. */
export async function measure<In, Out>(
  adapter: BenchAdapter<In, Out>,
  inputs: In[],
  passes: number,
  limits: BenchLimits,
): Promise<BenchSample<In, Out>[]> {
  // In a promise chain, so a `dispose` that throws before it returns one
  // rejects like any other.
  const free = () =>
    withDeadline(
      Promise.resolve().then(() => adapter.dispose()),
      limits.disposeMs,
      'dispose',
    );
  let stopped = false;
  const runs = async () => {
    // A load given up on may still finish: what it made is freed then.
    await adapter.load().finally(() => (stopped ? free().catch(() => {}) : undefined));
    const samples: BenchSample<In, Out>[] = [];
    // Pass -1 is the untimed one.
    for (let pass = -1; pass < passes; pass++) {
      for (const input of inputs) {
        if (stopped) return samples;
        const start = performance.now();
        const output = await adapter.run(input);
        if (pass >= 0) samples.push({ input, output, ms: performance.now() - start });
      }
    }
    return samples;
  };
  let samples;
  try {
    samples = await withDeadline(runs(), limits.adapterMs, 'the adapter');
  } catch (err) {
    stopped = true;
    // The error that stopped the runs is the one to report, not one from
    // freeing what is left of them.
    await free().catch(() => {});
    throw err;
  }
  await free();
  return samples;
}

/** The engine, size and precision a row is told apart by. */
export type RowName = Pick<BenchRow, 'engine' | 'size' | 'precision'>;

/** A row of one run: measured, or only named when its adapter was left
 *  out, as in a run filtered with `-t`. */
export type RunRow = BenchRow | (RowName & { leftOut: true });

/** A comparison of one run. */
export type RunComparison = Omit<BenchComparison, 'rows'> & { rows: RunRow[] };

/** The name of the row of `adapter`. */
export function rowName(adapter: BenchAdapter<never, unknown>): RowName {
  const { engine, size, precision } = adapter;
  return size === undefined ? { engine, precision } : { engine, size, precision };
}

/** What keeps a comparison out of a result file and is known before anything
 *  runs, each line starting with the comparison's title: an engine with no
 *  version in `engines`, two adapters of one name, a problem of its metrics,
 *  no inputs or no timed pass. */
export function comparisonProblems<In, Out>(
  spec: ComparisonSpec<In, Out>,
  adapters: BenchAdapter<In, Out>[],
  engines: Record<string, string>,
): string[] {
  const { title, method, metrics, inputs, passes } = spec;
  const problems = adapters
    .filter((adapter) => !Object.hasOwn(engines, adapter.engine))
    .map((adapter) => `no version of ${adapter.engine} in the engines of modelBench()`);
  // The format's own check, on rows that stand in for the measured ones.
  const values = Object.fromEntries(metrics.map((metric) => [metric.id, 0]));
  const check = { what: 'not run', passed: true };
  const format = benchResultProblems({
    model: 'model',
    date: '2000-01-01',
    machine: 'machine',
    browser: 'browser',
    engines: {
      ...Object.fromEntries(adapters.map((adapter) => [adapter.engine, 'any'])),
      ...engines,
    },
    comparisons: [
      { title, method, metrics, rows: adapters.map((a) => ({ ...rowName(a), values, check })) },
    ],
  });
  // As the benchmark names them: its adapters are the rows.
  problems.push(
    ...format.map((problem) =>
      problem
        .replace('result.comparisons[0].rows', 'adapters')
        .replace(/^result\.(comparisons\[0]\.)?/, ''),
    ),
  );
  if (inputs.length === 0) problems.push('no inputs');
  if (!Number.isInteger(passes) || passes < 1) problems.push('passes is not a whole number from 1');
  return problems.map((problem) => `${title}: ${problem}`);
}

/** The row of an adapter measured under `spec`: its numbers and its check,
 *  or `failed:` and the first line of why, with the `error` itself, when the
 *  adapter threw or outlived `limits`, its values are not one finite number
 *  from 0 per metric or its check does not say what it held and how it came
 *  out. */
export async function benchRow<In, Out>(
  adapter: BenchAdapter<In, Out>,
  spec: ComparisonSpec<In, Out>,
  limits: BenchLimits,
): Promise<{ row: BenchRow; error?: unknown }> {
  try {
    const samples = await measure(adapter, spec.inputs, spec.passes, limits);
    const values = spec.values(samples);
    const ids = spec.metrics.map((metric) => metric.id);
    const wrong = [...ids, ...Object.keys(values)].find(
      (id) => !ids.includes(id) || !Number.isFinite(values[id]) || values[id]! < 0,
    );
    if (wrong !== undefined) throw new Error(`the value of ${wrong} is not a metric's number`);
    const { what, passed } = spec.check(samples);
    if (typeof what !== 'string' || what.trim() === '') {
      throw new Error('the check does not say what it held');
    }
    if (typeof passed !== 'boolean') throw new Error('the check does not say how it came out');
    // The two fields alone: a result file takes no other.
    return { row: { ...rowName(adapter), values, check: { what, passed } } };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    const reason = `failed: ${message.split('\n')[0]}`;
    return { row: { ...rowName(adapter), notMeasured: reason }, error };
  }
}
