/** The Node side of a model benchmark: which directory one may run from, and
 *  the command that writes its result file for the page. */
import { existsSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { basename, resolve, sep } from 'node:path';
import type { BrowserCommand } from 'vitest/node';
import {
  benchResultProblems,
  isModelName,
  type BenchComparison,
  type BenchResult,
} from './result.ts';

/** What a benchmark file is named by. */
const SUFFIX = '.bench.ts';

/** Whether `path` is `dir` or lies in it. */
const isIn = (path: string, dir: string) => path === dir || path.startsWith(dir + sep);

/** The directory `value` names, as the file system spells it. Throws unless
 *  it is a directory that holds neither the home directory nor the repo: the
 *  page may read every file of it. */
export function benchDir(value: string | undefined, home: string, repo: string): string {
  const asked = resolve(value ?? '');
  if (!value || !existsSync(asked) || !statSync(asked).isDirectory()) {
    throw new Error('set RUNNTIME_BENCH_DIR to the directory of the benchmark');
  }
  const dir = realpathSync(asked);
  for (const kept of [home, repo]) {
    if (isIn(realpathSync(kept), dir)) {
      throw new Error(`RUNNTIME_BENCH_DIR holds ${kept}: give it a directory of its own`);
    }
  }
  return dir;
}

/** The spellings of each path of `names` a message can carry, each with its
 *  name: as given, as the file system spells it, with `/` for `\`, and each
 *  of these as a URL writes it. */
export function pathSpellings(names: Record<string, string>): Record<string, string> {
  const spellings: Record<string, string> = {};
  for (const [path, name] of Object.entries(names)) {
    const real = existsSync(path) ? realpathSync(path) : path;
    for (const spelling of [path, real].flatMap((p) => [p, p.replaceAll('\\', '/')])) {
      spellings[spelling] = name;
      spellings[encodeURI(spelling)] = name;
    }
  }
  return spellings;
}

/** A user's directory, under any of the places systems keep them. */
const USER_DIR = /(?:\/Users|\/home|[A-Za-z]:[\\/]Users)[\\/][^\\/\s"'<>]+/g;

/** `text` with every path of `names` replaced by its name, the longest
 *  first, and any user's directory left after that by `~`: an error message
 *  carries the paths of the machine it ran on, and a result file goes into a
 *  pull request. */
export function withoutPaths(text: string, names: Record<string, string>): string {
  const paths = Object.keys(names).sort((a, b) => b.length - a.length);
  return paths
    .reduce((clean, path) => clean.replaceAll(path, () => names[path]!), text)
    .replace(USER_DIR, '~');
}

/** What the Node side knows of a run. */
export interface BenchRun {
  /** The directory the benchmark files are in. */
  dir: string;
  /** The machine's chip and memory. */
  machine: string;
  /** The commit of this checkout, marked when it has changes on top. */
  commit: string;
  /** The paths of this machine a result file must not carry, each with the
   *  name that stands for it. */
  hide: Record<string, string>;
}

/** The local day of `time` as `YYYY-MM-DD`. */
export function dayOf(time: Date): string {
  const two = (n: number) => String(n).padStart(2, '0');
  return `${time.getFullYear()}-${two(time.getMonth() + 1)}-${two(time.getDate())}`;
}

/** The model the benchmark file at `testPath` is named after, `x` for
 *  `x.bench.ts`, and the path of its result file, `x.bench.json` next to it.
 *  Throws for a file outside `dir` or not named as a benchmark, and for an
 *  `x` that is not a model's name. */
export function benchFile(
  dir: string,
  testPath: string | undefined,
): { model: string; result: string } {
  if (!testPath || !isIn(resolve(testPath), dir) || !testPath.endsWith(SUFFIX)) {
    throw new Error(`${testPath} is not a ${SUFFIX} file of the benchmark directory`);
  }
  const model = basename(testPath, SUFFIX);
  if (!isModelName(model)) {
    throw new Error(
      `${basename(testPath)} is not named after a model: letters, digits, - and _ before ${SUFFIX}`,
    );
  }
  return { model, result: testPath.replace(/\.ts$/, '.json') };
}

/** Writes the result of the benchmark file at `testPath` to the path
 *  `benchFile` gives. Throws as `benchFile` does, and for a result that does
 *  not fit the format. No string of the file carries a path of this
 *  machine. */
export function writeBenchResult(
  run: BenchRun,
  testPath: string | undefined,
  page: Pick<BenchResult, 'browser' | 'engines' | 'comparisons'>,
): void {
  const file = benchFile(run.dir, testPath);
  const result: BenchResult = {
    model: file.model,
    date: dayOf(new Date()),
    machine: run.machine,
    browser: page.browser,
    engines: { ...page.engines, ruNNtime: run.commit },
    comparisons: page.comparisons,
  };
  const problems = benchResultProblems(result);
  if (problems.length > 0) throw new Error(`not a benchmark result:\n${problems.join('\n')}`);
  const clean = (_: string, value: unknown) =>
    typeof value === 'string' ? withoutPaths(value, run.hide) : value;
  writeFileSync(file.result, `${JSON.stringify(result, clean, 2)}\n`);
}

/** What the page sends with a finished benchmark. */
type PageResult = [
  browser: string,
  engines: Record<string, string>,
  comparisons: BenchComparison[],
];

/** The command the page calls before its adapters run. Throws as
 *  `benchFile` does. */
export const checkBenchFileCommand =
  (dir: string): BrowserCommand<[]> =>
  async ({ testPath }) => {
    benchFile(dir, testPath);
  };

/** The command the page calls once its adapters have run. */
export const writeBenchResultCommand =
  (run: BenchRun): BrowserCommand<PageResult> =>
  async ({ testPath }, browser, engines, comparisons) =>
    writeBenchResult(run, testPath, { browser, engines, comparisons });

declare module 'vitest/browser' {
  interface BrowserCommands {
    /** Throws when the file of the benchmark that calls it is not one
     *  `benchFile` takes. */
    checkBenchFile: () => Promise<void>;
    /** Writes the result file of the benchmark that calls it. */
    writeBenchResult: (...result: PageResult) => Promise<void>;
  }
}
