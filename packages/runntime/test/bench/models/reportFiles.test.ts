/** The readers of a report against files, a git repository and a Hub made
 *  for the test. */
import { execFileSync } from 'node:child_process';
import {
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
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import type { ParityFamily } from '../../../bench/models/report.ts';
import {
  branchKernelChanges,
  kernelChanges,
  parityFamilies,
  readBenchResult,
  readKernelAb,
  readWeights,
  sourceChanges,
  weightsFiles,
  writeReport,
} from '../../../bench/models/reportFiles.ts';
import { AB_CASES, abOf, family, HUB, resultOf, TABLE } from './reportFixtures.ts';

describe('the kernels of a branch', () => {
  describe('sourceChanges', () => {
    it('is the files of a diff, by what git says of each, with their paths in the package', () => {
      const diff = [
        ['A', 'packages/lib/src/a.ts'],
        ['M', 'packages/lib/src/core/m.ts'],
        ['T', 'packages/lib/src/t.ts'],
        ['D', 'packages/lib/src/d.ts'],
        ['R100', 'packages/lib/src/old.ts', 'packages/lib/src/new.ts'],
        ['R087', 'packages/lib/src/was.ts', 'packages/lib/src/is.ts'],
      ]
        .map((fields) => fields.map((field) => `${field}\0`).join(''))
        .join('');
      expect(sourceChanges(diff, 'packages/lib')).toEqual([
        { path: 'src/a.ts', change: 'added' },
        { path: 'src/core/m.ts', change: 'changed' },
        { path: 'src/t.ts', change: 'changed' },
        { path: 'src/d.ts', change: 'removed' },
        { path: 'src/new.ts', change: 'moved', from: 'src/old.ts' },
        { path: 'src/is.ts', change: 'moved and changed', from: 'src/was.ts' },
      ]);
    });

    it('is no file for no diff', () => {
      expect(sourceChanges('', 'packages/lib')).toEqual([]);
    });

    it('throws for a status it does not know', () => {
      expect(() => sourceChanges('U\0packages/lib/src/a.ts\0', 'packages/lib')).toThrow(
        'git diff gave a status of U',
      );
    });
  });

  describe('kernelChanges', () => {
    const KERNEL = "/** Log-mel. */\n'use gpu';\nexport const a = 1;";
    const PLAIN = "// Kernels carry 'use gpu'.\nexport const b = 2;";
    const changed = (path: string) => ({ path, change: 'changed' as const });
    const moved = (from: string, path: string) => ({ path, change: 'moved' as const, from });

    it('sorts the files of core by their directory, where they are or were', () => {
      const out = moved('src/core/kernels/toGpu.ts', 'src/core/gpu/toGpu.ts');
      const toZoo = moved('src/core/graph/ops/op.ts', 'src/zoo/toy/op.ts');
      const files = [
        changed('src/core/kernels/conv/conv1d.ts'),
        changed('src/core/kernels.ts'),
        changed('src/core/gpu/dispatch/conv.ts'),
        changed('src/core/gpu/eval.ts'),
        changed('src/core/graph/ops/conv/conv1d.ts'),
        changed('src/core/graph/ops.ts'),
        out,
        toZoo,
      ];
      expect(kernelChanges(files, () => [PLAIN])).toEqual({
        core: [changed('src/core/kernels/conv/conv1d.ts'), out],
        routes: [changed('src/core/gpu/dispatch/conv.ts')],
        ops: [changed('src/core/graph/ops/conv/conv1d.ts'), toZoo],
        zoo: [],
      });
    });

    it.each([
      { name: 'the directive on a line of its own', texts: [KERNEL], kernel: true },
      { name: 'the directive indented, in double quotes', texts: ['  "use gpu";'], kernel: true },
      { name: 'the directive on the side the branch leaves', texts: [KERNEL, PLAIN], kernel: true },
      { name: 'the directive on the side the branch makes', texts: [PLAIN, KERNEL], kernel: true },
      { name: 'the words in a comment', texts: [PLAIN], kernel: false },
      {
        name: 'the directive after blank lines only',
        texts: [`${'\n'.repeat(3)}'use gpu'`],
        kernel: true,
      },
      { name: 'no side', texts: [], kernel: false },
    ])('takes a zoo file with $name as a kernel file: $kernel', ({ texts, kernel }) => {
      const file = changed('src/zoo/whisper/logMel.ts');
      expect(kernelChanges([file], () => texts).zoo).toEqual(kernel ? [file] : []);
    });

    it('lists a kernel file that left the zoo', () => {
      const file = moved('src/zoo/toy/kernel.ts', 'src/core/kernels/kernel.ts');
      expect(kernelChanges([file], () => [KERNEL, KERNEL])).toMatchObject({
        core: [file],
        zoo: [file],
      });
    });

    it('looks for the directive within a line, however many blank ones a file has', () => {
      const file = changed('src/zoo/whisper/blank.ts');
      const start = performance.now();
      expect(kernelChanges([file], () => ['\n'.repeat(200_000)]).zoo).toEqual([]);
      expect(performance.now() - start).toBeLessThan(1000);
    });
  });

  describe('branchKernelChanges', () => {
    const root = realpathSync(mkdtempSync(join(tmpdir(), 'bench-kernels-')));
    const repo = join(root, 'repo');
    afterAll(() => rmSync(root, { recursive: true }));
    afterEach(() => vi.unstubAllEnvs());

    /** git on `dir`, whatever repository and settings the test runs under. */
    const gitIn =
      (dir: string) =>
      (...args: string[]) =>
        execFileSync(
          'git',
          ['-c', 'commit.gpgsign=false', '-c', 'core.hooksPath=/dev/null', ...args],
          {
            cwd: dir,
            encoding: 'utf8',
            stdio: ['ignore', 'pipe', 'ignore'],
            env: {
              PATH: process.env.PATH,
              GIT_CONFIG_GLOBAL: '/dev/null',
              GIT_CONFIG_NOSYSTEM: '1',
              GIT_AUTHOR_NAME: 't',
              GIT_AUTHOR_EMAIL: 't@example.com',
              GIT_COMMITTER_NAME: 't',
              GIT_COMMITTER_EMAIL: 't@example.com',
            },
          },
        );
    const git = gitIn(repo);
    const at = (path: string) => join(repo, 'packages/lib', path);
    const write = (path: string, text: string) => {
      mkdirSync(join(at(path), '..'), { recursive: true });
      writeFileSync(at(path), text);
    };
    const commit = (message: string) => {
      git('add', '-A');
      git('commit', '-q', '-m', message);
      return git('rev-parse', 'HEAD').trim();
    };
    /** A kernel file, long enough for git to follow when it moves. */
    const kernel = (name: string) => `'use gpu';\n${`export const ${name} = 1;\n`.repeat(20)}`;
    let fork: string;
    let head: string;

    beforeAll(() => {
      mkdirSync(repo);
      git('init', '-q', '-b', 'main');
      write('src/core/kernels/a.ts', kernel('a'));
      write('src/core/kernels/gone.ts', kernel('gone'));
      write('src/core/kernels/glu.ts', kernel('glu'));
      write('src/core/kernels/rms.ts', kernel('rms'));
      write('src/core/kernels/toGpu.ts', kernel('toGpu'));
      write('src/core/kernels/onMain.ts', kernel('onMain'));
      write('src/core/gpu/dispatch/conv.ts', 'export const route = 1;\n');
      write('src/core/graph/ops/op.ts', 'export const op = 1;\n');
      write('src/zoo/toy/kernel.ts', kernel('kernel'));
      write('src/zoo/toy/old.ts', kernel('old'));
      write('src/zoo/toy/was.ts', kernel('was'));
      write('src/zoo/toy/here.ts', kernel('here'));
      write('src/zoo/toy/model.ts', 'export const model = 1;\n');
      write('test/a.test.ts', 'export {};\n');
      fork = commit('base');

      git('checkout', '-q', '-b', 'port');
      write('src/core/kernels/a.ts', kernel('changed'));
      rmSync(at('src/core/kernels/gone.ts'));
      git('mv', at('src/core/kernels/glu.ts'), at('src/core/kernels/gated.ts'));
      git('mv', at('src/core/kernels/rms.ts'), at('src/core/kernels/norm.ts'));
      write('src/core/kernels/norm.ts', `${kernel('rms')}export const more = 1;\n`);
      git('mv', at('src/core/kernels/toGpu.ts'), at('src/core/gpu/toGpu.ts'));
      write('src/core/kernels/added.ts', kernel('added'));
      write('src/core/gpu/dispatch/conv.ts', 'export const route = 2;\n');
      write('src/core/graph/ops/op.ts', 'export const op = 2;\n');
      write('src/zoo/toy/kernel.ts', kernel('changedKernel'));
      rmSync(at('src/zoo/toy/old.ts'));
      // A kernel file at the base, a plain one on the branch.
      write('src/zoo/toy/was.ts', 'export const was = 1;\n');
      git('mv', at('src/zoo/toy/here.ts'), at('src/zoo/toy/there.ts'));
      write('src/zoo/toy/new.ts', kernel('new'));
      write('src/zoo/toy/plain.ts', 'export const plain = 1;\n');
      write('src/zoo/toy/model.ts', 'export const model = 2;\n');
      write('test/a.test.ts', 'export const t = 1;\n');
      commit('port');
      write('src/core/kernels/second.ts', kernel('second'));
      head = commit('port, second commit');

      // After the branch left it: not the branch's change.
      git('checkout', '-q', 'main');
      write('src/core/kernels/onMain.ts', kernel('later'));
      commit('later on main');
      // The branch with the base's later commit merged in.
      git('checkout', '-q', '-b', 'merged', 'port');
      git('merge', '-q', '--no-edit', 'main');
      // A history of its own.
      git('checkout', '-q', '--orphan', 'alone');
      commit('alone');
      // Two branches that each merged the other's first commit.
      git('checkout', '-q', '-b', 'left', fork);
      write('src/core/kernels/left.ts', kernel('left'));
      const left = commit('left');
      git('checkout', '-q', '-b', 'right', fork);
      write('src/core/kernels/right.ts', kernel('right'));
      const right = commit('right');
      git('merge', '-q', '--no-edit', left);
      git('checkout', '-q', 'left');
      git('merge', '-q', '--no-edit', right);

      git('checkout', '-q', 'port');
      // Not committed: not in the branch's diff.
      write('src/core/kernels/draft.ts', kernel('draft'));
      // The tips of every branch, and no commit under them.
      gitIn(root)('clone', '-q', '--depth', '1', '--no-single-branch', `file://${repo}`, 'shallow');
    });

    const byPath = (a: { path: string }, b: { path: string }) => a.path.localeCompare(b.path);
    const CORE = [
      { path: 'src/core/gpu/toGpu.ts', change: 'moved', from: 'src/core/kernels/toGpu.ts' },
      { path: 'src/core/kernels/a.ts', change: 'changed' },
      { path: 'src/core/kernels/added.ts', change: 'added' },
      { path: 'src/core/kernels/gated.ts', change: 'moved', from: 'src/core/kernels/glu.ts' },
      { path: 'src/core/kernels/gone.ts', change: 'removed' },
      {
        path: 'src/core/kernels/norm.ts',
        change: 'moved and changed',
        from: 'src/core/kernels/rms.ts',
      },
      { path: 'src/core/kernels/second.ts', change: 'added' },
    ];
    const expectPort = () => {
      const got = branchKernelChanges(repo, 'packages/lib', 'main');
      expect(got.base).toBe(`main at ${fork.slice(0, 8)}`);
      expect(got.fork).toBe(fork);
      expect(got.head).toBe(head);
      expect(got.commits).toBe(2);
      expect(got.core.sort(byPath)).toEqual(CORE);
      expect(got.routes).toEqual([{ path: 'src/core/gpu/dispatch/conv.ts', change: 'changed' }]);
      expect(got.ops).toEqual([{ path: 'src/core/graph/ops/op.ts', change: 'changed' }]);
      // Each read on the side it is on: the new one on the branch, the
      // removed one and the one that is no kernel file any more at the base.
      expect(got.zoo.sort(byPath)).toEqual([
        { path: 'src/zoo/toy/kernel.ts', change: 'changed' },
        { path: 'src/zoo/toy/new.ts', change: 'added' },
        { path: 'src/zoo/toy/old.ts', change: 'removed' },
        { path: 'src/zoo/toy/there.ts', change: 'moved', from: 'src/zoo/toy/here.ts' },
        { path: 'src/zoo/toy/was.ts', change: 'changed' },
      ]);
    };

    /** `check` with `branch` checked out. */
    const on = (branch: string, check: () => void) => {
      git('checkout', '-q', branch);
      try {
        check();
      } finally {
        git('checkout', '-q', 'port');
      }
    };

    it('is what the branch commits since it left the base', expectPort);

    it('reads its own repo when git is pointed at another', () => {
      const other = join(root, 'other');
      mkdirSync(other);
      gitIn(other)('init', '-q', '-b', 'main');
      vi.stubEnv('GIT_DIR', join(other, '.git'));
      vi.stubEnv('GIT_WORK_TREE', other);
      expectPort();
    });

    it("leaves out what the base's later commits do, merged into the branch or not", () => {
      on('merged', () => {
        const got = branchKernelChanges(repo, 'packages/lib', 'main');
        // The two of the branch and the merge.
        expect(got.commits).toBe(3);
        expect(got.core.sort(byPath)).toEqual(CORE);
      });
    });

    it.each(['HEAD', 'port'])('has no file and no commit against %s, the branch itself', (base) => {
      expect(branchKernelChanges(repo, 'packages/lib', base)).toEqual({
        base: `${base} at ${head.slice(0, 8)}`,
        fork: head,
        head,
        commits: 0,
        core: [],
        routes: [],
        ops: [],
        zoo: [],
      });
    });

    it.each([
      { base: 'nope', error: 'nope is not a commit of this repository' },
      { base: '--output=x', error: '--output=x is not a commit of this repository' },
      { base: 'HEAD:packages', error: 'HEAD:packages is not a commit of this repository' },
      { base: 'alone', error: 'this branch and alone share no commit in this clone' },
    ])('throws for the base $base', ({ base, error }) => {
      expect(() => branchKernelChanges(repo, 'packages/lib', base)).toThrow(error);
    });

    it('throws for a base the branch left at two commits', () => {
      on('left', () => {
        expect(() => branchKernelChanges(repo, 'packages/lib', 'right')).toThrow(
          'this branch left right at more than one commit: name one with -b',
        );
      });
    });

    it('throws in a clone too shallow to hold where the branch left the base', () => {
      expect(() =>
        branchKernelChanges(join(root, 'shallow'), 'packages/lib', 'origin/main'),
      ).toThrow('this branch and origin/main share no commit in this clone');
    });

    it("names a remote's branch without where git keeps it", () => {
      const clone = join(root, 'shallow');
      expect(branchKernelChanges(clone, 'packages/lib', 'refs/remotes/origin/port')).toMatchObject({
        base: `origin/port at ${head.slice(0, 8)}`,
        commits: 0,
      });
    });

    it('throws for a directory inside a repository', () => {
      expect(() => branchKernelChanges(join(repo, 'packages'), 'lib', 'main')).toThrow(
        `${join(repo, 'packages')} is not the top of a git repository`,
      );
    });

    it('throws with what git says where there is no repository', () => {
      expect(() => branchKernelChanges(root, 'packages/lib', 'main')).toThrow(
        /^git rev-parse exited with 128: fatal: not a git repository/,
      );
    });
  });
});

describe('weightsFiles', () => {
  it('is every safetensors file of every variant of every family, under whichever field', () => {
    // A `models` entry has more file fields than the manifest type names.
    const reverbLike = {
      modelPath: 't.safetensors',
      visionPath: 'v.safetensors',
      codecPath: 'c.safetensors',
      tokenizerPath: 'tokenizer.json',
      dtype: 'f32',
    } as const;
    const towers: ParityFamily = {
      manifest: {
        ...family.manifest,
        family: 'gemma',
        variants: [
          {
            name: 'F32',
            config: reverbLike,
            thresholds: {},
          },
          { name: 'F16', config: { modelPath: 'h.safetensors' }, thresholds: {} },
        ],
      },
    };
    expect(weightsFiles([family, towers])).toEqual([
      { family: 'whisper-tiny', variant: 'F16', url: 'whisper-tiny.safetensors' },
      { family: 'gemma', variant: 'F32', url: 't.safetensors' },
      { family: 'gemma', variant: 'F32', url: 'v.safetensors' },
      { family: 'gemma', variant: 'F32', url: 'c.safetensors' },
      { family: 'gemma', variant: 'F16', url: 'h.safetensors' },
    ]);
    expect(weightsFiles([])).toEqual([]);
  });
});

describe('the files of a report', () => {
  const root = realpathSync(mkdtempSync(join(tmpdir(), 'bench-report-')));
  afterAll(() => rmSync(root, { recursive: true }));
  const file = (name: string, text: string) => {
    const path = join(root, name);
    mkdirSync(join(path, '..'), { recursive: true });
    writeFileSync(path, text);
    return path;
  };

  describe('readBenchResult', () => {
    it('is the result a file holds', () => {
      const result = resultOf([{ engine: 'ruNNtime', precision: 'f16', notMeasured: 'no GPU' }]);
      expect(readBenchResult(file('whisper.bench.json', JSON.stringify(result)))).toEqual(result);
    });

    it.each([
      { name: 'no file', path: join(root, 'none.bench.json'), error: 'is not a JSON file' },
      {
        name: 'a file that is not JSON',
        path: file('text.bench.json', 'root:x:0'),
        error: 'is not a JSON file that can be read',
      },
      {
        name: 'a JSON file that is no result',
        path: file('list.bench.json', '[]'),
        error: 'is not a benchmark result:\nresult is not an object',
      },
    ])('throws for $name, in the words of the format', ({ path, error }) => {
      expect(() => readBenchResult(path)).toThrow(`${path} ${error}`);
    });

    it('throws with the first problems of a file that has many', () => {
      const fields = Object.fromEntries(Array.from({ length: 30 }, (_, i) => [`f${i}`, 0]));
      const path = file('many.bench.json', JSON.stringify(fields));
      const lines = (() => {
        try {
          readBenchResult(path);
          return [];
        } catch (err) {
          return String(err).split('\n');
        }
      })();
      // The first line, 20 problems, and the count of the rest: 30 fields
      // outside the format and the 6 of it that are missing.
      expect(lines).toHaveLength(22);
      expect(lines.at(-1)).toBe('and 16 more');
    });
  });

  describe('parityFamilies', () => {
    const manifests = file(
      'pkg/test/zoo/toy/parity.manifest.ts',
      [
        "export const A = { family: 'toy-a', variants: [] };",
        "export const B = { family: 'toy-b', variants: [] };",
        "export const NO_VARIANTS = { family: 'toy-c' };",
        "export const NAME = 'toy';",
      ].join('\n'),
    );
    const table = file('pkg/.parity/results/toy-a.md', TABLE);
    // Noon, so the day is the same in every time zone a test runs in.
    utimesSync(table, new Date(2026, 11, 8, 12), new Date(2026, 11, 8, 12));

    it("is every manifest a model's file exports, with the table and day of those that ran", async () => {
      expect(await parityFamilies('toy', join(root, 'pkg'))).toEqual({
        manifests,
        families: [
          {
            manifest: { family: 'toy-a', variants: [] },
            results: { table: TABLE, day: '2026-12-08' },
          },
          { manifest: { family: 'toy-b', variants: [] } },
        ],
      });
    });

    it('is no family, and the file looked for, for a model with no manifest', async () => {
      expect(await parityFamilies('other', join(root, 'pkg'))).toEqual({
        manifests: join(root, 'pkg/test/zoo/other/parity.manifest.ts'),
        families: [],
      });
    });
  });

  describe('readKernelAb', () => {
    const pkg = (name: string) => join(root, name);
    const run = (name: string, text = JSON.stringify(abOf().run)) => {
      const path = file(`${name}/.bench/run.json`, text);
      // Noon, so the day is the same in every time zone a test runs in.
      utimesSync(path, new Date(2026, 11, 11, 12), new Date(2026, 11, 11, 12));
      mkdirSync(join(root, name, '.bench/results'), { recursive: true });
    };

    it('is nothing for a package bench:ab did not run in', () => {
      expect(readKernelAb(pkg('no-ab'))).toBeUndefined();
    });

    it('is the run, its day and the cases of every kernel, a report.md next to them left out', () => {
      run('ab');
      file('ab/.bench/results/matmul.json', JSON.stringify(AB_CASES.slice(0, 3)));
      file('ab/.bench/results/conv.json', JSON.stringify(AB_CASES.slice(3)));
      file('ab/.bench/results/report.md', 'A: `main` (65e316e5), B: `HEAD` (37564006)');
      expect(readKernelAb(pkg('ab'))).toEqual(
        abOf({}, [...AB_CASES.slice(3), ...AB_CASES.slice(0, 3)]),
      );
    });

    it('is a run with no case for one that stopped before its first kernel', () => {
      file('ab-stopped/.bench/run.json', JSON.stringify(abOf().run));
      expect(readKernelAb(pkg('ab-stopped'))).toMatchObject({ run: abOf().run, cases: [] });
    });

    it('reads outputs that could not be compared, null in the file, as infinitely apart', () => {
      run('ab-null');
      const [measured] = AB_CASES;
      file(
        'ab-null/.bench/results/matmul.json',
        JSON.stringify([{ ...measured, maxAbsDiff: Infinity }]),
      );
      expect(readKernelAb(pkg('ab-null'))?.cases).toEqual([{ ...measured, maxAbsDiff: Infinity }]);
    });

    it.each([
      { name: 'no JSON', text: 'A: `main`', error: 'is not a JSON file that can be read' },
      { name: 'no object', text: '[]', error: 'is not a file of bench:ab' },
      {
        name: 'a run with no commit',
        text: JSON.stringify({ ...abOf().run, baseCommit: undefined }),
        error: 'is not a file of bench:ab',
      },
      {
        name: 'a run that does not say what -k left out',
        text: JSON.stringify({ ...abOf().run, leftOut: undefined }),
        error: 'is not a file of bench:ab',
      },
      {
        name: 'a kernel that is no name',
        text: JSON.stringify({ ...abOf().run, kernels: ['matmul', 1] }),
        error: 'is not a file of bench:ab',
      },
    ])('throws for a run.json that is $name', ({ text, error }) => {
      run('ab-bad-run', text);
      expect(() => readKernelAb(pkg('ab-bad-run'))).toThrow(
        `${join(root, 'ab-bad-run/.bench/run.json')} ${error}`,
      );
    });

    it.each([
      { name: 'no JSON', text: '| kernel |' },
      { name: 'no list', text: '{}' },
      { name: 'a case with no name', text: JSON.stringify([{ kernel: 'conv', note: 'failed' }]) },
      {
        name: 'a case with neither numbers nor a note',
        text: JSON.stringify([{ kernel: 'conv', case: 'conv1d' }]),
      },
      {
        name: 'a case with a verdict of its own',
        text: JSON.stringify([
          { ...AB_CASES[0], comparison: { ...AB_CASES[0]!.comparison, verdict: 'fine' } },
        ]),
      },
      {
        name: 'a case with no output difference',
        text: JSON.stringify([{ ...AB_CASES[0], maxAbsDiff: undefined }]),
      },
    ])('throws for the cases of a kernel that are $name', ({ text }) => {
      run('ab-bad-cases');
      const path = file('ab-bad-cases/.bench/results/conv.json', text);
      expect(() => readKernelAb(pkg('ab-bad-cases'))).toThrow(`${path} is not a`);
    });
  });

  describe('readWeights', () => {
    afterEach(() => vi.unstubAllGlobals());
    const pkg = join(root, 'licensed');
    file('licensed/package.json', JSON.stringify({ name: 'runntime', license: 'MIT' }));
    const families = (...urls: string[]): ParityFamily[] => [
      {
        manifest: {
          ...family.manifest,
          variants: urls.map((modelPath, i) => ({
            name: `V${i}`,
            config: { modelPath },
            thresholds: {},
          })),
        },
      },
    ];
    /** Stubs the Hub: `answer` replies to each request. Returns the URLs
     *  requested. */
    const hub = (answer: (url: string) => Response | Promise<Response>) => {
      const asked: string[] = [];
      vi.stubGlobal('fetch', async (url: string) => {
        asked.push(url);
        return answer(url);
      });
      return asked;
    };
    const api = 'https://huggingface.co/api/models/software-mansion/runntime-whisper/revision';

    it('asks the Hub once for each repository and revision, and for no other file', async () => {
      const asked = hub((url) =>
        Response.json({
          sha: 'c0ffee',
          cardData: url.includes('/main?') ? { license: 'apache-2.0' } : { license: ['mit'] },
          siblings: [
            { rfilename: 'tiny/f16/model.safetensors', size: 75_540_168 },
            { rfilename: 'README.md' },
            { rfilename: 'broken.safetensors', size: -5 },
            { rfilename: 'endless.safetensors', size: 1.5 },
            'tokenizer.json',
          ],
        }),
      );
      const pinned = HUB.replace('main', 'e0d9ccd2');
      const weights = await readWeights(
        families(
          `${HUB}/tiny/f16/model.safetensors`,
          `${HUB}/tiny/int8/model.safetensors`,
          `${pinned}/x.safetensors`,
          'local.safetensors',
        ),
        pkg,
      );
      expect(asked).toEqual([`${api}/main?blobs=true`, `${api}/e0d9ccd2?blobs=true`]);
      const sizes = { 'tiny/f16/model.safetensors': 75_540_168 };
      expect(weights.code).toBe('MIT');
      expect(weights.files).toHaveLength(4);
      // Strict: a file with an invalid size is no key, and a license that
      // is not a string is no field.
      expect(weights.repos).toStrictEqual([
        {
          repo: 'software-mansion/runntime-whisper',
          revision: 'main',
          commit: 'c0ffee',
          license: 'apache-2.0',
          sizes,
        },
        {
          repo: 'software-mansion/runntime-whisper',
          revision: 'e0d9ccd2',
          commit: 'c0ffee',
          sizes,
        },
      ]);
    });

    it('names the license a card calls other', async () => {
      hub(() =>
        Response.json({
          sha: 'c0ffee',
          cardData: { license: 'other', license_name: 'flux-1-dev-non-commercial-license' },
          siblings: [],
        }),
      );
      const { repos } = await readWeights(families(`${HUB}/x.safetensors`), pkg);
      expect(repos).toMatchObject([{ license: 'other: flux-1-dev-non-commercial-license' }]);
    });

    it('gives the Hub a limit of time', async () => {
      const signals: unknown[] = [];
      vi.stubGlobal('fetch', async (_: string, init?: RequestInit) => {
        signals.push(init?.signal);
        return Response.json({});
      });
      await readWeights(families(`${HUB}/x.safetensors`), pkg);
      expect(signals).toEqual([expect.any(AbortSignal)]);
    });

    it.each([
      {
        name: 'answers with an error',
        answer: () => new Response('', { status: 404 }),
        why: /^HTTP 404$/,
      },
      {
        name: 'keeps private or does not have',
        answer: () => new Response('', { status: 401 }),
        why: 'HTTP 401: private, or no such repository',
      },
      {
        name: 'answers for with no commit',
        answer: () => Response.json({ siblings: [] }),
        why: 'not a model of the Hub',
      },
      {
        name: 'answers with no model',
        answer: () => Response.json({ error: 'x' }),
        why: 'not a model of the Hub',
      },
      { name: 'answers with no JSON', answer: () => new Response('<html>'), why: /JSON/ },
      {
        name: 'cannot be reached',
        answer: () => Promise.reject(new Error('fetch failed')),
        why: 'fetch failed',
      },
    ])('says why for a repository the Hub $name', async ({ answer, why }) => {
      hub(answer);
      const { repos } = await readWeights(families(`${HUB}/x.safetensors`), pkg);
      expect(repos).toEqual([
        {
          repo: 'software-mansion/runntime-whisper',
          revision: 'main',
          notRead: expect.stringMatching(why),
        },
      ]);
    });

    it('asks nothing for a model with no weights file on the Hub', async () => {
      const asked = hub(() => Response.json({}));
      expect(await readWeights(families('local.safetensors'), pkg)).toEqual({
        code: 'MIT',
        files: [{ family: 'whisper-tiny', variant: 'V0', url: 'local.safetensors' }],
        repos: [],
      });
      expect(asked).toEqual([]);
    });

    it('throws for a package that states no license', async () => {
      file('unlicensed/package.json', JSON.stringify({ name: 'runntime' }));
      await expect(readWeights([], join(root, 'unlicensed'))).rejects.toThrow(
        `${join(root, 'unlicensed')}/package.json states no license`,
      );
    });
  });

  describe('writeReport', () => {
    it('writes the page, over one that is there', () => {
      const path = file('whisper.report.html', 'old');
      writeReport(path, '<p>new</p>');
      expect(readFileSync(path, 'utf8')).toBe('<p>new</p>');
    });

    it('throws for a link and leaves the file it points at', () => {
      const kept = file('kept.txt', 'kept');
      const link = join(root, 'link.report.html');
      symlinkSync(kept, link);
      expect(() => writeReport(link, '<p>new</p>')).toThrow('is a link');
      expect(readFileSync(kept, 'utf8')).toBe('kept');
    });
  });
});
