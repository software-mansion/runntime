/** The model benchmark project:
 *  `RUNNTIME_BENCH_DIR=<dir> pnpm --filter runntime bench:model` runs the
 *  `*.bench.ts` files of a directory outside the repo against this checkout,
 *  in headless Chromium on the real GPU. Kept out of `vitest.config.ts` so
 *  `pnpm test` never runs it. */
import { execFileSync } from 'node:child_process';
import { cpus, homedir, totalmem } from 'node:os';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { playwright } from '@vitest/browser-playwright';
import typegpu from 'unplugin-typegpu/vite';
import { defineConfig } from 'vitest/config';
import {
  benchDir,
  checkBenchFileCommand,
  pathSpellings,
  writeBenchResultCommand,
} from './write.ts';

// Through `resolve`, which drops the `/` a directory's URL ends with.
const at = (path: string) => resolve(fileURLToPath(new URL(path, import.meta.url)));

const REPO = at('../../../..');
/** Where the benchmark of a model lives: its `*.bench.ts` files, its own
 *  dependencies, and the result files once they ran. */
const DIR = benchDir(process.env.RUNNTIME_BENCH_DIR, homedir(), REPO);

/** Set by `bench:ab model`: the `src` a run measures in place of this
 *  checkout's, and the directory its result goes to. */
const { RUNNTIME_BENCH_SRC: SRC, RUNNTIME_BENCH_OUT: OUT } = process.env;
if (Boolean(SRC) !== Boolean(OUT)) {
  throw new Error('RUNNTIME_BENCH_SRC and RUNNTIME_BENCH_OUT are set together, by bench:ab model');
}

const [chip] = cpus();
if (!chip) throw new Error('the machine reports no CPU');

const git = (...args: string[]) =>
  execFileSync('git', args, { cwd: REPO, encoding: 'utf8' }).trim();
// What a measurement depends on: the library, this base and the installed versions.
const changed = git('status', '--porcelain', '--', 'packages/runntime', 'pnpm-lock.yaml');

export default defineConfig({
  root: at('../..'),
  plugins: [typegpu()],
  optimizeDeps: {
    // Scanned up front for their dependencies: bundling one mid-run reloads
    // the page and drops the suite. The directory is a path, not a pattern.
    entries: [`${DIR.replace(/[()[\]{}*?!]/g, '\\$&')}/**/*.bench.ts`],
    // Bundled anew each run: the cache does not know which directory, or
    // which versions in it, its bundles came from.
    force: true,
  },
  resolve: {
    alias: {
      // What a benchmark imports from this checkout: the base and the library.
      '@bench': at('..'),
      '@runntime': SRC || at('../../src'),
    },
    // A benchmark's own copy would be a second TypeGPU next to the library's.
    dedupe: ['typegpu'],
  },
  server: { fs: { allow: [REPO, DIR] } },
  test: {
    name: 'models',
    dir: DIR,
    include: ['**/*.bench.ts'],
    // The page runs engines from outside the repo: it gets no command that
    // writes a file or drives the browser but the one below.
    api: { allowWrite: false, allowExec: false },
    // One file at a time: each loads whole models onto the one GPU.
    fileParallelism: false,
    // None: a test is one adapter over the whole input set, under the limit
    // the suite gives it.
    testTimeout: 0,
    browser: {
      enabled: true,
      headless: true,
      // They would land next to the benchmark files.
      screenshotFailures: false,
      provider: playwright({
        launchOptions: { channel: 'chromium', args: ['--enable-unsafe-webgpu'] },
      }),
      instances: [{ browser: 'chromium' }],
      commands: {
        checkBenchFile: checkBenchFileCommand(DIR),
        writeBenchResult: writeBenchResultCommand({
          dir: DIR,
          machine: `${chip.model}, ${Math.round(totalmem() / 2 ** 30)} GB`,
          commit: git('rev-parse', '--short', 'HEAD'),
          dirty: changed !== '',
          hide: pathSpellings({ [DIR]: '<bench>', [REPO]: '<repo>', [homedir()]: '~' }),
          out: OUT || undefined,
        }),
      },
    },
  },
});
