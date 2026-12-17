import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import type { BenchComparison, BenchResult } from '../../../bench/models/result.ts';
import type { RunRow } from '../../../bench/models/run.ts';
import {
  benchDir,
  benchFile,
  pathSpellings,
  withoutPaths,
  writeBenchResult,
  type BenchRun,
} from '../../../bench/models/write.ts';

// A home directory with a repo and a benchmark directory in it, and a link
// to the last.
const root = realpathSync(mkdtempSync(join(tmpdir(), 'bench-write-')));
const home = join(root, 'home');
const repo = join(home, 'runntime');
const bench = join(home, 'benches', 'whisper');
const link = join(root, 'link');
mkdirSync(repo, { recursive: true });
mkdirSync(bench, { recursive: true });
symlinkSync(bench, link);
afterAll(() => rmSync(root, { recursive: true }));

describe('benchDir', () => {
  it.each([
    { name: 'a directory of its own', value: bench },
    { name: 'a link to one', value: link },
  ])('is $name as the file system spells it', ({ value }) => {
    expect(benchDir(value, home, repo)).toBe(bench);
  });

  it.each([
    { name: 'nothing', value: undefined, error: 'set RUNNTIME_BENCH_DIR' },
    { name: 'an empty name', value: '', error: 'set RUNNTIME_BENCH_DIR' },
    { name: 'no directory', value: join(root, 'none'), error: 'set RUNNTIME_BENCH_DIR' },
    { name: 'the home directory', value: home, error: `holds ${home}` },
    { name: 'a directory over the home directory', value: root, error: `holds ${home}` },
    { name: 'the repo', value: repo, error: `holds ${repo}` },
  ])('throws for $name', ({ value, error }) => {
    expect(() => benchDir(value, home, repo)).toThrow(error);
  });
});

describe('withoutPaths', () => {
  const names = {
    '/Users/ada': '~',
    '/Users/ada/benches/whisper': '<bench>',
    '/Users/ada/runntime': '<repo>',
  };

  it.each([
    {
      name: 'the benchmark directory in a URL, not cut at the home directory before it',
      text: 'Failed to fetch http://localhost:5173/Users/ada/benches/whisper/whisper.bench.ts',
      want: 'Failed to fetch http://localhost:5173<bench>/whisper.bench.ts',
    },
    {
      name: 'the repo, twice',
      text: '/Users/ada/runntime/src/a.ts imports /Users/ada/runntime/src/b.ts',
      want: '<repo>/src/a.ts imports <repo>/src/b.ts',
    },
    {
      name: 'a path under the home directory that is neither',
      text: 'no such file /Users/ada/Library/model.onnx',
      want: 'no such file ~/Library/model.onnx',
    },
    {
      name: "another user's directory",
      text: 'cannot read /home/grace/models/a.onnx or C:\\Users\\grace\\a.onnx',
      want: 'cannot read ~/models/a.onnx or ~\\a.onnx',
    },
    { name: 'a text with none of the paths', text: 'device lost', want: 'device lost' },
  ])('replaces $name', ({ text, want }) => {
    expect(withoutPaths(text, names)).toBe(want);
  });

  it('replaces a path by its name as written, `$` and all', () => {
    expect(withoutPaths('in /opt/bench', { '/opt/bench': '$&$1' })).toBe('in $&$1');
  });
});

describe('pathSpellings', () => {
  it('names a path as given, as the file system spells it, and as a URL writes both', () => {
    const spaced = join(root, 'my benches');
    mkdirSync(spaced);
    const spacedLink = join(root, 'my link');
    symlinkSync(spaced, spacedLink);
    expect(pathSpellings({ [spacedLink]: '<bench>' })).toEqual({
      [spacedLink]: '<bench>',
      [spaced]: '<bench>',
      [spacedLink.replace(' ', '%20')]: '<bench>',
      [spaced.replace(' ', '%20')]: '<bench>',
    });
  });

  it('writes a path of `\\` with `/` too', () => {
    expect(pathSpellings({ 'C:\\benches\\whisper': '<bench>' })).toMatchObject({
      'C:\\benches\\whisper': '<bench>',
      'C:/benches/whisper': '<bench>',
    });
  });
});

describe('benchFile', () => {
  it('is the model a file is named after and its result file next to it', () => {
    expect(benchFile(bench, join(bench, 'yolo26-seg.bench.ts'))).toEqual({
      model: 'yolo26-seg',
      result: join(bench, 'yolo26-seg.bench.json'),
    });
  });

  it.each(['whisper.v2.bench.ts', 'my model.bench.ts', '.bench.ts'])(
    'throws for %s, not named after a model',
    (name) => {
      expect(() => benchFile(bench, join(bench, name))).toThrow(
        `${name} is not named after a model: letters, digits, - and _ before .bench.ts`,
      );
    },
  );
});

describe('writeBenchResult', () => {
  const run: BenchRun = {
    dir: bench,
    machine: 'Apple M2 Pro, 32 GB',
    commit: '37564006',
    dirty: false,
    hide: { [bench]: '<bench>', [home]: '~' },
  };
  const comparison = (reason: string): BenchComparison => ({
    title: 'End to end',
    method: 'Four clips.',
    metrics: [{ id: 'ms', label: 'Time', unit: 'ms', digits: 0, better: 'lower' }],
    rows: [
      {
        engine: 'ruNNtime',
        precision: 'f16',
        values: { ms: 1 / 3 },
        check: { what: 'the text is the reference', passed: true },
      },
      { engine: 'transformers.js', precision: 'q4', notMeasured: reason },
    ],
  });
  const page = (reason = 'failed: device lost') => ({
    browser: 'Chromium 143, WebGPU on apple metal-3',
    engines: { 'transformers.js': '4.0.0' },
    comparisons: [comparison(reason)],
  });
  const read = (name: string): unknown => JSON.parse(readFileSync(join(bench, name), 'utf8'));

  it('writes the result next to the benchmark file, named after its model', () => {
    writeBenchResult(run, join(bench, 'whisper.bench.ts'), page());
    const now = new Date();
    expect(read('whisper.bench.json')).toEqual({
      model: 'whisper',
      date: [now.getFullYear(), now.getMonth() + 1, now.getDate()]
        .map((n) => String(n).padStart(2, '0'))
        .join('-'),
      machine: 'Apple M2 Pro, 32 GB',
      browser: 'Chromium 143, WebGPU on apple metal-3',
      engines: { 'transformers.js': '4.0.0', ruNNtime: '37564006' },
      comparisons: [comparison('failed: device lost')],
    });
  });

  it("gives ruNNtime the checkout's commit over one the page sends", () => {
    const sent = { ...page(), engines: { 'transformers.js': '4.0.0', ruNNtime: 'v9' } };
    writeBenchResult(run, join(bench, 'commit.bench.ts'), sent);
    expect(read('commit.bench.json')).toMatchObject({ engines: { ruNNtime: '37564006' } });
  });

  it('writes no path of the machine', () => {
    const reason = `failed: no such file ${bench}/audio/a.wav under ${home}/Library`;
    writeBenchResult(run, join(bench, 'paths.bench.ts'), page(reason));
    expect(read('paths.bench.json')).toMatchObject({
      comparisons: [
        { rows: [{}, { notMeasured: 'failed: no such file <bench>/audio/a.wav under ~/Library' }] },
      ],
    });
  });

  describe('with a directory for the result', () => {
    const out = join(root, 'ab', 'A0');
    const left: RunRow = { engine: 'transformers.js', precision: 'q4', leftOut: true };
    const [said] = page().comparisons;
    const [ruNNtime] = said!.rows;

    it('writes the rows that ran there, and nothing next to the benchmark file', () => {
      const ranFirst = { ...said!, rows: [ruNNtime!, left] };
      const ranNone = { ...said!, title: 'The model alone', rows: [left] };
      const sent = { ...page(), comparisons: [ranFirst, ranNone] };
      // In a directory of the benchmark's, as a second file of the name may be.
      const path = join(bench, 'sizes', 'ab.bench.ts');
      // With uncommitted changes, as the checkout of an A/B may have.
      expect(writeBenchResult({ ...run, dirty: true, out }, path, sent)).toBeUndefined();
      expect(JSON.parse(readFileSync(join(out, 'sizes', 'ab.bench.json'), 'utf8'))).toMatchObject({
        model: 'ab',
        comparisons: [{ title: 'End to end', rows: [ruNNtime] }],
      });
      expect(existsSync(join(bench, 'sizes'))).toBe(false);
    });

    it('writes nothing, and says so, when no row ran', () => {
      const sent = { ...page(), comparisons: [{ ...said!, rows: [left] }] };
      expect(writeBenchResult({ ...run, out }, join(bench, 'none.bench.ts'), sent)).toBe(
        'none.bench.json not written: no row ran',
      );
      expect(existsSync(join(out, 'none.bench.json'))).toBe(false);
    });
  });

  describe('for a run that left rows out', () => {
    const measured = {
      engine: 'transformers.js',
      precision: 'q4',
      values: { ms: 2 },
      check: { what: 'the text is the reference', passed: true },
    };
    const left: RunRow = { engine: 'ruNNtime', precision: 'f16', leftOut: true };
    /** The page of a run of the second row alone, with `rows` for its rows
     *  when given. */
    const second = (rows: RunRow[] = [left, measured]) => {
      const [said] = page().comparisons;
      return { ...page(), comparisons: [{ ...said!, rows }] };
    };
    const path = (model: string) => join(bench, `${model}.bench.ts`);
    const text = (model: string) => readFileSync(join(bench, `${model}.bench.json`), 'utf8');
    /** Rewrites the result file of `model` with `change` made to it. */
    const rewrite = (model: string, change: (result: BenchResult) => BenchResult) =>
      writeFileSync(
        join(bench, `${model}.bench.json`),
        JSON.stringify(change(JSON.parse(text(model)) as BenchResult)),
      );

    it('puts the rows it ran in the file that is there, and keeps the others', () => {
      writeBenchResult(run, path('again'), page());
      expect(writeBenchResult(run, path('again'), second())).toBeUndefined();
      expect(read('again.bench.json')).toMatchObject({
        comparisons: [{ rows: [comparison('').rows[0], measured] }],
      });
    });

    it('puts a row that failed over one that was measured', () => {
      const failed = { engine: 'ruNNtime', precision: 'f16', notMeasured: 'failed: device lost' };
      writeBenchResult(run, path('failed'), page());
      const other: RunRow = { engine: 'transformers.js', precision: 'q4', leftOut: true };
      expect(writeBenchResult(run, path('failed'), second([failed, other]))).toBeUndefined();
      expect(read('failed.bench.json')).toMatchObject({
        comparisons: [{ rows: [failed, comparison('failed: device lost').rows[1]] }],
      });
    });

    it('takes a file that lists its engines in another order and has a note', () => {
      writeBenchResult(run, path('order'), page());
      rewrite('order', (result) => ({
        ...result,
        engines: { ruNNtime: '37564006', 'transformers.js': '4.0.0' },
        comparisons: result.comparisons.map((c) => ({ ...c, note: 'The q4 file is 40 MB.' })),
      }));
      expect(writeBenchResult(run, path('order'), second())).toBeUndefined();
      expect(read('order.bench.json')).toMatchObject({
        comparisons: [{ note: 'The q4 file is 40 MB.', rows: [{}, measured] }],
      });
    });

    it('takes a file whose method was written without a path of the machine', () => {
      const withPath = (sent: ReturnType<typeof second>) => ({
        ...sent,
        comparisons: sent.comparisons.map((c) => ({ ...c, method: `Clips of ${bench}/audio.` })),
      });
      writeBenchResult(run, path('hidden'), withPath(page()));
      expect(writeBenchResult(run, path('hidden'), withPath(second()))).toBeUndefined();
      expect(read('hidden.bench.json')).toMatchObject({
        comparisons: [{ method: 'Clips of <bench>/audio.', rows: [{}, measured] }],
      });
    });

    const other = 'holds other comparisons, metrics or rows';
    it.each<{
      name: string;
      model: string;
      now?: BenchRun;
      sent?: ReturnType<typeof second>;
      why: string;
    }>([
      {
        name: 'the checkout has uncommitted changes',
        model: 'dirty',
        now: { ...run, dirty: true },
        why: 'the checkout has uncommitted changes',
      },
      {
        name: 'the file is of another commit',
        model: 'commit',
        now: { ...run, commit: 'c8617129' },
        why: 'commit.bench.json is of another ruNNtime commit or other engine versions',
      },
      {
        name: 'the file is of another engine version',
        model: 'engine',
        sent: { ...second(), engines: { 'transformers.js': '4.3.1' } },
        why: 'engine.bench.json is of another ruNNtime commit or other engine versions',
      },
      {
        name: 'the file is of another machine',
        model: 'machine',
        now: { ...run, machine: 'Apple M4, 16 GB' },
        why: 'machine.bench.json is of another machine',
      },
      {
        name: 'the file is of another browser',
        model: 'browser',
        sent: { ...second(), browser: 'Chromium 150' },
        why: 'browser.bench.json is of another browser',
      },
      {
        name: 'the file has another method',
        model: 'method',
        sent: {
          ...second(),
          comparisons: second().comparisons.map((c) => ({ ...c, method: 'Forty clips.' })),
        },
        why: `method.bench.json ${other}`,
      },
      {
        name: 'the file has another metric',
        model: 'metric',
        sent: {
          ...second(),
          comparisons: second().comparisons.map((c) => ({ ...c, metrics: [] })),
        },
        why: `metric.bench.json ${other}`,
      },
      {
        name: 'the file has no comparison of the run',
        model: 'count',
        sent: { ...second(), comparisons: [...second().comparisons, ...second().comparisons] },
        why: `count.bench.json ${other}`,
      },
      {
        name: 'the file names a row another way',
        model: 'named',
        sent: second([{ ...left, size: 'tiny' }, measured]),
        why: `named.bench.json ${other}`,
      },
      {
        name: 'the file has its rows in another order',
        model: 'sorted',
        sent: second([measured, left]),
        why: `sorted.bench.json ${other}`,
      },
      {
        name: 'the file has a row less',
        model: 'less',
        sent: second([left, measured, { engine: 'ONNX Runtime', precision: 'q4', leftOut: true }]),
        why: `less.bench.json ${other}`,
      },
    ])('keeps the file as it is and says why when $name', ({ model, now = run, sent, why }) => {
      writeBenchResult(run, path(model), page());
      const was = text(model);
      expect(writeBenchResult(now, path(model), sent ?? second())).toBe(
        `${model}.bench.json not written: the run left rows out, and ${why}`,
      );
      expect(text(model)).toBe(was);
    });

    it('keeps a file of another day', () => {
      writeBenchResult(run, path('day'), page());
      rewrite('day', (result) => ({ ...result, date: '2026-01-01' }));
      expect(writeBenchResult(run, path('day'), second())).toBe(
        'day.bench.json not written: the run left rows out, and day.bench.json is of 2026-01-01, not of today',
      );
    });

    it('keeps a file older than a source file next to it', () => {
      const dir = join(bench, 'edited');
      mkdirSync(dir);
      writeBenchResult(run, join(dir, 'edited.bench.ts'), page());
      // Not a source file, and one changed before the result was written.
      const later = new Date(Date.now() + 60_000);
      const earlier = new Date(Date.now() - 60_000);
      for (const [name, time] of [
        ['notes.zip', later],
        ['other.bench.json', later],
        ['wer.ts', earlier],
      ] as const) {
        writeFileSync(join(dir, name), '');
        utimesSync(join(dir, name), time, time);
      }
      expect(writeBenchResult(run, join(dir, 'edited.bench.ts'), second())).toBeUndefined();

      writeFileSync(join(dir, 'clips.json'), '[]');
      utimesSync(join(dir, 'clips.json'), later, later);
      expect(writeBenchResult(run, join(dir, 'edited.bench.ts'), second())).toBe(
        'edited.bench.json not written: the run left rows out, and clips.json changed since edited.bench.json was written',
      );
    });

    it.each([
      {
        name: 'no file',
        model: 'absent',
        held: undefined,
        why: 'there is no result file to put its rows in',
      },
      {
        name: 'a file that holds no result',
        model: 'held',
        held: '{}',
        why: 'held.bench.json holds no benchmark result',
      },
      {
        name: 'a file that is no JSON',
        model: 'torn',
        held: '{',
        why: 'torn.bench.json holds no benchmark result',
      },
    ])('writes nothing next to $name, and says why', ({ model, held, why }) => {
      if (held !== undefined) writeFileSync(join(bench, `${model}.bench.json`), held);
      expect(writeBenchResult(run, path(model), second())).toBe(
        `${model}.bench.json not written: the run left rows out, and ${why}`,
      );
      if (held === undefined) expect(() => text(model)).toThrow();
      else expect(text(model)).toBe(held);
    });

    it('writes nothing for a run of no row', () => {
      const none = second([left, { engine: 'transformers.js', precision: 'q4', leftOut: true }]);
      expect(writeBenchResult(run, path('none'), none)).toBe(
        'none.bench.json not written: the run left rows out, and no row ran',
      );
      expect(() => read('none.bench.json')).toThrow();
    });
  });

  it.each([
    { name: 'no test file', testPath: undefined, error: 'is not a .bench.ts file' },
    {
      name: 'a file outside the directory',
      testPath: join(repo, 'whisper.bench.ts'),
      error: 'is not a .bench.ts file',
    },
    {
      name: 'a file that climbs out of the directory',
      testPath: join(bench, '..', '..', 'runntime', 'out.bench.ts'),
      error: 'is not a .bench.ts file',
    },
    {
      name: 'a file not named as a benchmark',
      testPath: join(bench, 'whisper.test.ts'),
      error: 'is not a .bench.ts file',
    },
    {
      name: 'a file not named after a model',
      testPath: join(bench, 'whisper.v2.bench.ts'),
      error: 'is not named after a model',
    },
    {
      name: 'a result that does not fit the format',
      testPath: join(bench, 'broken.bench.ts'),
      page: { ...page(), comparisons: [] },
      error: 'not a benchmark result',
    },
  ])('throws and writes nothing for $name', ({ testPath, page: sent = page(), error }) => {
    expect(() => writeBenchResult(run, testPath, sent)).toThrow(error);
    expect(() => read('broken.bench.json')).toThrow();
    expect(() => readFileSync(join(repo, 'whisper.bench.json'))).toThrow();
    expect(() => readFileSync(join(repo, 'out.bench.json'))).toThrow();
  });
});
