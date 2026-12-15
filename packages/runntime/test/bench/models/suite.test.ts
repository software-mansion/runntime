import { vi } from 'vitest';
import type { BenchAdapter, ComparisonSpec } from '../../../bench/models/run.ts';

/** What `modelBench` registers, kept here to be run by hand. */
const registered = vi.hoisted(() => ({
  before: [] as (() => Promise<void>)[],
  after: [] as (() => Promise<void>)[],
  tests: new Map<string, () => Promise<void>>(),
  suite: '',
  write: vi.fn(),
  check: vi.fn(),
}));

vi.mock('vitest/browser', () => ({
  commands: { writeBenchResult: registered.write, checkBenchFile: registered.check },
}));
vi.mock('vitest', async (importOriginal) => ({
  ...(await importOriginal<typeof import('vitest')>()),
  beforeAll: (fn: () => Promise<void>) => registered.before.push(fn),
  afterAll: (fn: () => Promise<void>) => registered.after.push(fn),
  describe: (name: string, fn: () => void) => {
    registered.suite = name;
    fn();
  },
  it: (name: string, fn: () => Promise<void>) =>
    registered.tests.set(`${registered.suite} > ${name}`, fn),
}));

// The real ones: the mock above is what `suite.ts` registers with.
const { afterEach, beforeEach, describe, expect, it } =
  await vi.importActual<typeof import('vitest')>('vitest');
const { modelBench } = await import('../../../bench/models/suite.ts');

const ENGINES = { 'transformers.js': '3.7.1' };
const BROWSER = 'Chromium 131, WebGPU on apple metal-3';

function adapter(engine: string, run = async (x: number) => 2 * x): BenchAdapter<number, number> {
  return {
    engine,
    size: 'tiny',
    precision: 'f16',
    load: async () => {},
    run,
    dispose: async () => {},
  };
}

const spec: ComparisonSpec<number, number> = {
  title: 'Doubling',
  method: 'Two numbers, each doubled.',
  metrics: [{ id: 'sum', label: 'Sum', unit: '', digits: 0, better: 'higher' }],
  inputs: [1, 2],
  passes: 1,
  values: (samples) => ({ sum: samples.reduce((s, x) => s + x.output, 0) }),
  check: (samples) => ({ what: 'two runs', passed: samples.length === 2 }),
};

/** The row of an adapter that ran under `spec`. */
const row = (engine: string) => ({
  engine,
  size: 'tiny',
  precision: 'f16',
  values: { sum: 6 },
  check: { what: 'two runs', passed: true },
});

const runHooks = async (hooks: (() => Promise<void>)[]) => {
  for (const hook of hooks) await hook();
};

beforeEach(() => {
  registered.before.length = 0;
  registered.after.length = 0;
  registered.tests.clear();
  registered.write.mockReset();
  registered.check.mockReset();
  vi.stubGlobal('navigator', {
    userAgent: 'Mozilla/5.0 HeadlessChrome/131.0.0.0 Chrome/131.0.0.0 Safari/537.36',
    gpu: { requestAdapter: async () => ({ info: { vendor: 'apple', architecture: 'metal-3' } }) },
  });
});

afterEach(() => vi.unstubAllGlobals());

describe('modelBench', () => {
  it('registers a test per adapter and writes their rows once they ran', async () => {
    const { size: _, ...sizeless } = adapter('transformers.js');
    const bench = modelBench(ENGINES);
    bench.comparison(spec, [adapter('ruNNtime'), sizeless]);
    bench.comparison({ ...spec, title: 'Again' }, [adapter('ruNNtime')]);
    expect([...registered.tests.keys()]).toEqual([
      'Doubling > ruNNtime tiny f16',
      'Doubling > transformers.js f16',
      'Again > ruNNtime tiny f16',
    ]);
    await runHooks(registered.before);
    for (const test of registered.tests.values()) await test();
    await runHooks(registered.after);
    const { size: __, ...sizelessRow } = row('transformers.js');
    const { method, metrics } = spec;
    expect(registered.write.mock.calls).toEqual([
      [
        BROWSER,
        ENGINES,
        [
          { title: 'Doubling', method, metrics, rows: [row('ruNNtime'), sizelessRow] },
          { title: 'Again', method, metrics, rows: [row('ruNNtime')] },
        ],
      ],
    ]);
  });

  it.each([
    {
      name: 'an adapter that threw',
      run: async () => {
        throw new Error('device lost');
      },
      check: spec.check,
      error: 'device lost',
      written: {
        engine: 'ruNNtime',
        size: 'tiny',
        precision: 'f16',
        notMeasured: 'failed: device lost',
      },
    },
    {
      name: 'a row whose check did not pass',
      run: undefined,
      check: () => ({ what: 'outputs differ', passed: false }),
      error: 'outputs differ',
      written: { ...row('ruNNtime'), check: { what: 'outputs differ', passed: false } },
    },
  ])('fails the test of $name, and still writes its row', async (c) => {
    modelBench(ENGINES).comparison({ ...spec, check: c.check }, [adapter('ruNNtime', c.run)]);
    await runHooks(registered.before);
    await expect(registered.tests.get('Doubling > ruNNtime tiny f16')!()).rejects.toThrow(c.error);
    await runHooks(registered.after);
    expect(registered.write.mock.calls[0]![2][0].rows).toEqual([c.written]);
  });

  it('names the row of an adapter that did not run', async () => {
    const bench = modelBench(ENGINES);
    bench.comparison(spec, [adapter('ruNNtime')]);
    bench.comparison({ ...spec, title: 'Again' }, [adapter('ruNNtime')]);
    await runHooks(registered.before);
    await registered.tests.get('Doubling > ruNNtime tiny f16')!();
    await runHooks(registered.after);
    const [, , comparisons] = registered.write.mock.calls[0]!;
    expect(comparisons.map((c: { rows: unknown[] }) => c.rows)).toEqual([
      [row('ruNNtime')],
      [{ engine: 'ruNNtime', size: 'tiny', precision: 'f16', leftOut: true }],
    ]);
  });

  it('writes nothing when the browser was not read', async () => {
    modelBench(ENGINES).comparison(spec, [adapter('ruNNtime')]);
    await runHooks(registered.after);
    expect(registered.write).not.toHaveBeenCalled();
  });

  it('stops before the runs for a file whose result could not be written', async () => {
    registered.check.mockRejectedValue(new Error('whisper.v2.bench.ts is not named after a model'));
    modelBench(ENGINES).comparison(spec, [adapter('ruNNtime')]);
    await expect(runHooks(registered.before)).rejects.toThrow('is not named after a model');
  });

  it('throws before a test is registered on an engine with no version', () => {
    expect(() => modelBench(ENGINES).comparison(spec, [adapter('ONNX Runtime')])).toThrow(
      'Doubling: no version of ONNX Runtime in the engines of modelBench()',
    );
    expect(registered.tests.size).toBe(0);
  });

  it.each([
    { name: 'without WebGPU', navigator: { userAgent: 'Mozilla/5.0 Chrome/131.0.0.0' } },
    {
      name: 'with no GPU adapter',
      navigator: {
        userAgent: 'Mozilla/5.0 Chrome/131.0.0.0',
        gpu: { requestAdapter: async () => null },
      },
    },
    {
      name: 'that is not Chromium',
      navigator: {
        userAgent: 'Mozilla/5.0 Firefox/141.0',
        gpu: {
          requestAdapter: async () => ({ info: { vendor: 'apple', architecture: 'metal-3' } }),
        },
      },
    },
  ])('stops before the runs in a browser $name', async (c) => {
    vi.stubGlobal('navigator', c.navigator);
    modelBench(ENGINES).comparison(spec, [adapter('ruNNtime')]);
    await expect(runHooks(registered.before)).rejects.toThrow(
      'a model benchmark runs in Chromium with WebGPU',
    );
  });
});
