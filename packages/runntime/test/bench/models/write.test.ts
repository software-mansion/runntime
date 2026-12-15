import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import type { BenchComparison } from '../../../bench/models/result.ts';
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
