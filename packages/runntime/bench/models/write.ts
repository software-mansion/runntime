/** The Node side of a model benchmark: which directory one may run from, and
 *  the command that writes its result file for the page. */
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { basename, dirname, join, relative, resolve, sep } from 'node:path';
import type { BrowserCommand } from 'vitest/node';
import {
  benchResultProblems,
  isBenchResult,
  isModelName,
  type BenchComparison,
  type BenchResult,
  type BenchRow,
} from './result.ts';
import type { RunComparison, RunRow } from './run.ts';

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
  /** The commit of this checkout. */
  commit: string;
  /** Whether the checkout has changes on top of the commit. */
  dirty: boolean;
  /** The paths of this machine a result file must not carry, each with the
   *  name that stands for it. */
  hide: Record<string, string>;
  /** The directory the result goes to in place of the benchmark's own, in a
   *  run of `bench:ab model`. `commit` stays the checkout's there, on the
   *  side that measures the base too. */
  out?: string;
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

/** Whether `row` was measured in the run. */
const ran = (row: RunRow): row is BenchRow => !('leftOut' in row);

/** What two comparisons share when one can take rows of the other: the
 *  title, the method, the metrics and the names of the rows, in order. */
const shapeOf = ({ title, method, metrics, rows }: RunComparison | BenchComparison) => [
  title,
  method,
  metrics,
  rows.map(({ engine, size, precision }) => [engine, size, precision]),
];

/** `engines` by name, so the order they were listed in does not count. */
const byName = (engines: Record<string, string>) =>
  Object.entries(engines).sort(([a], [b]) => (a < b ? -1 : 1));

/** The files a benchmark is made of, by their extension. */
const SOURCE = /\.(ts|js|mjs|json)$/;

/** A source file next to the result file at `path` that changed after it
 *  was written, when there is one. */
function changedSince(path: string): string | undefined {
  const written = statSync(path).mtimeMs;
  return readdirSync(dirname(path)).find(
    (name) =>
      SOURCE.test(name) &&
      !name.endsWith('.bench.json') &&
      statSync(join(dirname(path), name)).mtimeMs > written,
  );
}

/** The result in `file` that the rows a run left out can come from, or why
 *  none can. `result` is of the run, with the rows of `comparisons` that
 *  ran, and `same` holds a value of the run against one of the file. */
function keptFor(
  result: BenchResult,
  comparisons: RunComparison[],
  file: string,
  dirty: boolean,
  same: (mine: unknown, theirs: unknown) => boolean,
): BenchResult | string {
  const name = basename(file);
  if (!result.comparisons.some((c) => c.rows.length > 0)) return 'no row ran';
  if (dirty) return 'the checkout has uncommitted changes';
  if (!existsSync(file)) return 'there is no result file to put its rows in';
  let kept: unknown;
  try {
    kept = JSON.parse(readFileSync(file, 'utf8'));
  } catch {
    kept = undefined;
  }
  if (!isBenchResult(kept)) return `${name} holds no benchmark result`;
  if (kept.date !== result.date) return `${name} is of ${kept.date}, not of today`;
  if (!same(result.machine, kept.machine)) return `${name} is of another machine`;
  if (!same(result.browser, kept.browser)) return `${name} is of another browser`;
  if (!same(byName(result.engines), byName(kept.engines))) {
    return `${name} is of another ruNNtime commit or other engine versions`;
  }
  if (!same(comparisons.map(shapeOf), kept.comparisons.map(shapeOf))) {
    return `${name} holds other comparisons, metrics or rows`;
  }
  const changed = changedSince(file);
  if (changed !== undefined) return `${changed} changed since ${name} was written`;
  return kept;
}

/** Writes the result of the benchmark file at `testPath` to the path
 *  `benchFile` gives. No string of the file carries a path of this machine.
 *
 *  A run that left rows out puts the rows it ran, a failed one too, in the
 *  result file that is there. A row is left out when its adapter did not
 *  run: filtered with `-t`, or after a run that stopped early. For that the
 *  checkout has to be as committed, and the file of today, of the same
 *  machine, browser, engine versions, ruNNtime commit and comparisons, with
 *  no source file next to it changed since. Otherwise nothing is written,
 *  and why is returned.
 *
 *  With `run.out` the file goes to that directory and holds the rows that
 *  ran and no others: the file next to the benchmark is not read or written.
 *
 *  Throws as `benchFile` does, and for a result that does not fit the
 *  format. */
export function writeBenchResult(
  run: BenchRun,
  testPath: string | undefined,
  page: { browser: string; engines: Record<string, string>; comparisons: RunComparison[] },
): string | undefined {
  const { model, result: beside } = benchFile(run.dir, testPath);
  const name = basename(beside);
  // Under `out` as under the run's directory: two files may share a name.
  const file = run.out === undefined ? beside : join(run.out, relative(run.dir, resolve(beside)));
  const clean = (_: string, value: unknown) =>
    typeof value === 'string' ? withoutPaths(value, run.hide) : value;
  const result: BenchResult = {
    model,
    date: dayOf(new Date()),
    machine: run.machine,
    browser: page.browser,
    engines: {
      ...page.engines,
      ruNNtime: run.commit + (run.dirty ? ' with uncommitted changes' : ''),
    },
    comparisons: page.comparisons.map((c) => ({ ...c, rows: c.rows.filter(ran) })),
  };

  if (run.out !== undefined) {
    result.comparisons = result.comparisons.filter((c) => c.rows.length > 0);
    if (result.comparisons.length === 0) return `${name} not written: no row ran`;
    mkdirSync(dirname(file), { recursive: true });
  } else if (page.comparisons.some((c) => !c.rows.every(ran))) {
    // The file holds its strings without the paths of this machine.
    const same = (mine: unknown, theirs: unknown) =>
      JSON.stringify(mine, clean) === JSON.stringify(theirs);
    const kept = keptFor(result, page.comparisons, file, run.dirty, same);
    if (typeof kept === 'string') {
      return `${name} not written: the run left rows out, and ${kept}`;
    }
    result.comparisons = page.comparisons.map((comparison, i) => ({
      ...kept.comparisons[i]!,
      ...comparison,
      rows: comparison.rows.map((row, j) => (ran(row) ? row : kept.comparisons[i]!.rows[j]!)),
    }));
  }
  const problems = benchResultProblems(result);
  if (problems.length > 0) throw new Error(`not a benchmark result:\n${problems.join('\n')}`);
  writeFileSync(file, `${JSON.stringify(result, clean, 2)}\n`);
  return undefined;
}

/** What the page sends once its adapters have run. */
type PageResult = [browser: string, engines: Record<string, string>, comparisons: RunComparison[]];

/** The command the page calls before its adapters run. Throws as
 *  `benchFile` does. */
export const checkBenchFileCommand =
  (dir: string): BrowserCommand<[]> =>
  async ({ testPath }) => {
    benchFile(dir, testPath);
  };

/** The command the page calls once its adapters have run. Prints why a
 *  result was not written. */
export const writeBenchResultCommand =
  (run: BenchRun): BrowserCommand<PageResult> =>
  async ({ testPath }, browser, engines, comparisons) => {
    const notWritten = writeBenchResult(run, testPath, { browser, engines, comparisons });
    if (notWritten !== undefined) console.error(`warning: ${notWritten}`);
  };

declare module 'vitest/browser' {
  interface BrowserCommands {
    /** Throws when the file of the benchmark that calls it is not one
     *  `benchFile` takes. */
    checkBenchFile: () => Promise<void>;
    /** Writes the result file of the benchmark that calls it. */
    writeBenchResult: (...result: PageResult) => Promise<void>;
  }
}
