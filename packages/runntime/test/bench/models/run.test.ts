import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  benchRow,
  comparisonProblems,
  measure,
  type BenchAdapter,
  type BenchLimits,
  type ComparisonSpec,
} from '../../../bench/models/run.ts';

/** Longer than any test's runs take. */
const LIMITS: BenchLimits = { adapterMs: 60_000, disposeMs: 60_000 };

type Step = 'load' | 'run' | 'dispose';

/** An adapter that doubles its input and logs every call. `fail` names the
 *  call that throws: `run: 3` is the third run. */
function doubler(log: string[], fail: Partial<Record<Step, number>> = {}) {
  const calls: Record<Step, number> = { load: 0, run: 0, dispose: 0 };
  const step = (name: Step, entry: string) => {
    log.push(entry);
    if (++calls[name] === fail[name]) throw new Error(`${name} threw`);
  };
  const adapter: BenchAdapter<number, number> = {
    engine: 'ruNNtime',
    size: 'tiny',
    precision: 'f16',
    load: async () => step('load', 'load'),
    run: async (x) => (step('run', `run ${x}`), 2 * x),
    dispose: async () => step('dispose', 'dispose'),
  };
  return adapter;
}

const spec: ComparisonSpec<number, number> = {
  title: 'Doubling',
  method: 'Two numbers, each doubled.',
  metrics: [
    { id: 'sum', label: 'Sum', unit: '', digits: 0, better: 'higher' },
    { id: 'third', label: 'A third', unit: '', digits: 2, better: 'lower' },
  ],
  inputs: [1, 2],
  passes: 2,
  values: (samples) => ({ sum: samples.reduce((s, x) => s + x.output, 0), third: 1 / 3 }),
  check: (samples) => ({ what: 'four runs', passed: samples.length === 4 }),
};

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe('measure', () => {
  it('loads once, runs an untimed pass, then the timed ones, and frees', async () => {
    const log: string[] = [];
    const samples = await measure(doubler(log), spec.inputs, spec.passes, LIMITS);
    // Three passes over [1, 2]: the first is not in the samples.
    expect(log).toEqual(['load', ...Array(3).fill(['run 1', 'run 2']).flat(), 'dispose']);
    expect(samples.map((s) => [s.input, s.output])).toEqual([
      [1, 2],
      [2, 4],
      [1, 2],
      [2, 4],
    ]);
  });

  it('clocks each timed run on its own, load and the untimed pass left out', async () => {
    // The clock moves only inside a call: 1000 ms in load, 7 ms times n in
    // the nth run.
    let now = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    let runs = 0;
    const adapter: BenchAdapter<number, number> = {
      ...doubler([]),
      load: async () => void (now += 1000),
      run: async (x) => ((now += 7 * ++runs), x),
    };
    const samples = await measure(adapter, [1, 2], 1, LIMITS);
    // Runs 1 and 2 are the untimed pass, 3 and 4 the timed one.
    expect(samples.map((s) => s.ms)).toEqual([21, 28]);
  });

  it.each([
    { name: 'load throws', fail: { load: 1 }, error: 'load threw', runs: 0 },
    { name: 'a run of the untimed pass throws', fail: { run: 2 }, error: 'run threw', runs: 2 },
    { name: 'a timed run throws', fail: { run: 5 }, error: 'run threw', runs: 5 },
    {
      name: 'a run and then dispose throw',
      fail: { run: 3, dispose: 1 },
      error: 'run threw',
      runs: 3,
    },
  ])('frees the adapter once and throws the first error when $name', async (c) => {
    const log: string[] = [];
    await expect(measure(doubler(log, c.fail), spec.inputs, spec.passes, LIMITS)).rejects.toThrow(
      c.error,
    );
    expect(log.filter((entry) => entry.startsWith('run'))).toHaveLength(c.runs);
    expect(log.filter((entry) => entry === 'dispose')).toHaveLength(1);
    expect(log.at(-1)).toBe('dispose');
  });

  it('throws when dispose throws after runs that went through', async () => {
    const log: string[] = [];
    await expect(
      measure(doubler(log, { dispose: 1 }), spec.inputs, spec.passes, LIMITS),
    ).rejects.toThrow('dispose threw');
    expect(log.filter((entry) => entry === 'dispose')).toHaveLength(1);
  });

  it('gives up on a run that never settles, frees the adapter and starts no other run', async () => {
    vi.useFakeTimers();
    const log: string[] = [];
    let release = () => {};
    const adapter: BenchAdapter<number, number> = {
      ...doubler(log),
      run: (x) => (log.push(`run ${x}`), new Promise((resolve) => (release = () => resolve(x)))),
    };
    const thrown = expect(
      measure(adapter, [1, 2], 1, { ...LIMITS, adapterMs: 500 }),
    ).rejects.toThrow('the adapter took over 500 ms');
    await vi.advanceTimersByTimeAsync(500);
    await thrown;
    // The stuck run comes back after the deadline: the loop stops there.
    release();
    await vi.runAllTimersAsync();
    expect(log).toEqual(['load', 'run 1', 'dispose']);
  });

  it('frees what a load made after it was given up on, and runs nothing', async () => {
    vi.useFakeTimers();
    const log: string[] = [];
    let release = () => {};
    const adapter: BenchAdapter<number, number> = {
      ...doubler(log),
      load: () => (log.push('load'), new Promise((resolve) => (release = resolve))),
    };
    const thrown = expect(
      measure(adapter, [1, 2], 1, { ...LIMITS, adapterMs: 500 }),
    ).rejects.toThrow('the adapter took over 500 ms');
    await vi.advanceTimersByTimeAsync(500);
    await thrown;
    expect(log).toEqual(['load', 'dispose']);
    release();
    await vi.runAllTimersAsync();
    expect(log).toEqual(['load', 'dispose', 'dispose']);
  });

  it.each([
    { name: 'runs that went through', fail: {}, error: 'dispose took over 500 ms' },
    { name: 'a run that threw', fail: { run: 1 }, error: 'run threw' },
  ])('gives up on a dispose that never settles after $name', async ({ fail, error }) => {
    vi.useFakeTimers();
    const adapter = { ...doubler([], fail), dispose: () => new Promise<void>(() => {}) };
    const thrown = expect(
      measure(adapter, spec.inputs, spec.passes, { ...LIMITS, disposeMs: 500 }),
    ).rejects.toThrow(error);
    await vi.advanceTimersByTimeAsync(500);
    await thrown;
  });

  it.each([
    { name: 'runs that went through', fail: {}, error: 'dispose threw' },
    { name: 'a run that threw', fail: { run: 1 }, error: 'run threw' },
  ])('takes a dispose that throws before it returns a promise, after $name', async (c) => {
    const adapter: BenchAdapter<number, number> = {
      ...doubler([], c.fail),
      dispose: () => {
        throw new Error('dispose threw');
      },
    };
    await expect(measure(adapter, spec.inputs, spec.passes, LIMITS)).rejects.toThrow(c.error);
  });

  it('leaves no timer behind', async () => {
    vi.useFakeTimers();
    await measure(doubler([]), spec.inputs, spec.passes, LIMITS);
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe('benchRow', () => {
  it('is the values at full precision and the check of the timed runs', async () => {
    expect(await benchRow(doubler([]), spec, LIMITS)).toStrictEqual({
      row: {
        engine: 'ruNNtime',
        size: 'tiny',
        precision: 'f16',
        // 2 + 4 + 2 + 4 over the two timed passes.
        values: { sum: 12, third: 1 / 3 },
        check: { what: 'four runs', passed: true },
      },
    });
  });

  it('has no size for an adapter without one, and carries a failed check', async () => {
    const { size: _, ...sizeless } = doubler([]);
    const failing = { ...spec, check: () => ({ what: 'outputs differ', passed: false }) };
    expect(await benchRow(sizeless, failing, LIMITS)).toStrictEqual({
      row: {
        engine: 'ruNNtime',
        precision: 'f16',
        values: { sum: 12, third: 1 / 3 },
        check: { what: 'outputs differ', passed: false },
      },
    });
  });

  it('leaves out what a check holds besides its two fields', async () => {
    const check = () => ({ what: 'four runs', passed: true, wer: 0.07 });
    const { row } = await benchRow(doubler([]), { ...spec, check }, LIMITS);
    expect(row).toHaveProperty('check', { what: 'four runs', passed: true });
  });

  it.each([
    {
      name: 'the adapter throws',
      adapter: doubler([], { run: 1 }),
      values: spec.values,
      check: spec.check,
      reason: 'failed: run threw',
      error: 'run threw',
    },
    {
      name: 'the adapter throws a message of several lines',
      adapter: {
        ...doubler([]),
        load: async () => {
          throw new Error('no such export\n  at load (onnx.ts:12)');
        },
      },
      values: spec.values,
      check: spec.check,
      reason: 'failed: no such export',
      error: 'no such export\n  at load (onnx.ts:12)',
    },
    {
      // 1 / 0: a clip that took 0 ms on the page's clock.
      name: 'a value is not finite',
      adapter: doubler([]),
      values: () => ({ sum: Infinity, third: 0.5 }),
      check: spec.check,
      reason: "failed: the value of sum is not a metric's number",
      error: "the value of sum is not a metric's number",
    },
    {
      name: 'a value is below 0',
      adapter: doubler([]),
      values: () => ({ sum: 12, third: -0.5 }),
      check: spec.check,
      reason: "failed: the value of third is not a metric's number",
      error: "the value of third is not a metric's number",
    },
    {
      name: 'a metric has no value',
      adapter: doubler([]),
      values: () => ({ sum: 12 }),
      check: spec.check,
      reason: "failed: the value of third is not a metric's number",
      error: "the value of third is not a metric's number",
    },
    {
      name: 'a value is of no metric',
      adapter: doubler([]),
      values: () => ({ sum: 12, third: 0.5, Sum: 12 }),
      check: spec.check,
      reason: "failed: the value of Sum is not a metric's number",
      error: "the value of Sum is not a metric's number",
    },
    {
      name: 'the check does not say what it held',
      adapter: doubler([]),
      values: spec.values,
      check: () => ({ what: ' ', passed: true }),
      reason: 'failed: the check does not say what it held',
      error: 'the check does not say what it held',
    },
    {
      name: 'what the check held is not text',
      adapter: doubler([]),
      values: spec.values,
      check: () => ({ what: 4 as unknown as string, passed: true }),
      reason: 'failed: the check does not say what it held',
      error: 'the check does not say what it held',
    },
    {
      name: 'the check does not say how it came out',
      adapter: doubler([]),
      values: spec.values,
      check: () => ({ what: 'four runs', passed: 'yes' as unknown as boolean }),
      reason: 'failed: the check does not say how it came out',
      error: 'the check does not say how it came out',
    },
  ])('is a failed row, with its error, when $name', async (c) => {
    const { row, error } = await benchRow(
      c.adapter,
      { ...spec, values: c.values, check: c.check },
      LIMITS,
    );
    expect(row).toStrictEqual({
      engine: 'ruNNtime',
      size: 'tiny',
      precision: 'f16',
      notMeasured: c.reason,
    });
    expect(error).toEqual(new Error(c.error));
  });
});

describe('comparisonProblems', () => {
  const engines = { ruNNtime: '37564006' };

  it('finds none in a spec whose engines have versions', () => {
    expect(comparisonProblems(spec, [doubler([])], engines)).toEqual([]);
  });

  it.each([
    {
      name: 'an engine with no version',
      spec,
      adapters: [{ ...doubler([]), engine: 'ONNX Runtime' }],
      want: ['Doubling: no version of ONNX Runtime in the engines of modelBench()'],
    },
    {
      name: 'two adapters of one engine, size and precision',
      spec,
      adapters: [doubler([]), doubler([])],
      want: ['Doubling: adapters repeats a row'],
    },
    {
      name: 'no adapters',
      spec,
      adapters: [],
      want: ['Doubling: adapters is not a non-empty list'],
    },
    {
      name: 'two metrics with one id',
      spec: { ...spec, metrics: [spec.metrics[0]!, spec.metrics[0]!] },
      adapters: [doubler([])],
      want: ['Doubling: metrics repeats an id'],
    },
    {
      name: 'no inputs',
      spec: { ...spec, inputs: [] },
      adapters: [doubler([])],
      want: ['Doubling: no inputs'],
    },
    {
      name: 'no timed pass',
      spec: { ...spec, passes: 0 },
      adapters: [doubler([])],
      want: ['Doubling: passes is not a whole number from 1'],
    },
    {
      name: 'half a pass',
      spec: { ...spec, passes: 1.5 },
      adapters: [doubler([])],
      want: ['Doubling: passes is not a whole number from 1'],
    },
  ])('$name', ({ spec: broken, adapters, want }) => {
    expect(comparisonProblems(broken, adapters, engines)).toEqual(want);
  });
});
