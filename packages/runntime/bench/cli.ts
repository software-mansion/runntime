/** `pnpm bench:ab kernels [-b <ref>] [-k matmul,reduce]`: copies `src` of the
 *  commit the checkout left the base ref at to `.bench/base`, runs the kernel
 *  A/B in headless Chromium and prints the report as a table, with a markdown
 *  copy for the pull request in `.bench/results/report.md` and what was
 *  compared in `.bench/run.json`.
 *
 *  `RUNNTIME_BENCH_DIR=<dir> pnpm bench:ab model [<file>] [-b <ref>] [-t <rows>] [-r <rounds>]`:
 *  runs ruNNtime's rows of the model benchmarks of `<dir>` on that base `src`
 *  and on this checkout's, `rounds` times each in turns, and prints a table
 *  per benchmark, with a markdown copy in `.bench/models`. */
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs, styleText } from 'node:util';
import { formatModelAb, modelAbCases } from './models/ab.ts';
import { isBenchResult, type BenchResult } from './models/result.ts';
import { benchDir } from './models/write.ts';
import { formatTable, formatTerminal, type AbRun, type CaseResult, type Verdict } from './stats.ts';

const pkg = fileURLToPath(new URL('..', import.meta.url));
const base = `${pkg}.bench/base`;
const results = `${pkg}.bench/results`;
const models = `${pkg}.bench/models`;
/** The result files of the rounds of a model A/B. */
const roundsDir = `${models}/rounds`;

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    base: { type: 'string', short: 'b', default: 'origin/main' },
    kernels: { type: 'string', short: 'k' },
    // The rows a model A/B runs, as vitest's `-t` takes them.
    rows: { type: 'string', short: 't', default: 'ruNNtime' },
    rounds: { type: 'string', short: 'r', default: '5' },
  },
});
const [mode, ...benchFiles] = positionals;
const rounds = Number(values.rounds);
const known = readdirSync(`${pkg}bench/kernels`)
  .filter((f) => f.endsWith('.ab.ts'))
  .map((f) => f.slice(0, -'.ab.ts'.length));

// Before anything is cleared: a run that cannot start keeps the results of
// the one before it.
if (mode === 'kernels') {
  const unknown = values.kernels?.split(',').filter((k) => !known.includes(k)) ?? [];
  if (unknown.length > 0) {
    console.error(`no bench/kernels/<name>.ab.ts for: ${unknown.join(', ')}`);
    console.error(`-k takes: ${known.join(', ')}`);
    process.exit(1);
  }
} else if (mode === 'model' && Number.isInteger(rounds) && rounds >= 2) {
  // Two rounds at least: one has no spread to hold a difference against.
  try {
    // As the benchmark's own config reads it, and with its message.
    const repo = fileURLToPath(new URL('../../..', import.meta.url));
    benchDir(process.env.RUNNTIME_BENCH_DIR, homedir(), repo);
  } catch (err) {
    console.error(err instanceof Error ? err.message : err);
    process.exit(1);
  }
} else {
  console.error('usage: pnpm bench:ab kernels [-b <ref>] [-k matmul,reduce]');
  console.error(
    '       RUNNTIME_BENCH_DIR=<dir> pnpm bench:ab model [<file>] [-b <ref>] [-t <rows>] [-r <rounds, from 2>]',
  );
  process.exit(1);
}

const git = (...args: string[]) => execFileSync('git', args, { cwd: pkg, encoding: 'utf8' }).trim();
// Where the checkout left the base: A without the base's later commits.
const sha = git('rev-parse', '--short', git('merge-base', values.base, 'HEAD'));
const head = git('rev-parse', '--short', 'HEAD');
const dirty = git('status', '--porcelain', 'src') ? ' + uncommitted changes' : '';
const title = `A: \`${values.base}\` where \`HEAD\` left it (${sha}), B: \`HEAD\` (${head})${dirty}`;

// Each mode clears the base and its own results, and keeps the other's. A
// model A/B keeps the tables of the models run before it.
const cleared = mode === 'model' ? [roundsDir] : [results, `${pkg}.bench/run.json`];
for (const path of [base, ...cleared]) rmSync(path, { recursive: true, force: true });
mkdirSync(base, { recursive: true });
execFileSync('sh', ['-c', `git archive ${sha} src | tar -x -C "${base}"`], { cwd: pkg });

if (mode === 'model') process.exit(modelAb());

mkdirSync(results, { recursive: true });
const files = values.kernels?.split(',').map((k) => `bench/kernels/${k}.ab.ts`) ?? [];
const run = spawnSync(
  'pnpm',
  ['exec', 'vitest', 'run', '--config', 'bench/vitest.config.ts', ...files],
  { cwd: pkg, stdio: 'inherit' },
);

const rows = readdirSync(results)
  .filter((f) => f.endsWith('.json'))
  .flatMap((f) => JSON.parse(readFileSync(`${results}/${f}`, 'utf8')) as CaseResult[]);
writeFileSync(`${results}/report.md`, `${title}\n\n${formatTable(rows)}\n`);
const ranKernels = values.kernels?.split(',') ?? known;
const ran: AbRun = {
  base: values.base,
  baseCommit: sha,
  head,
  dirty: dirty !== '',
  kernels: ranKernels,
  leftOut: known.filter((k) => !ranKernels.includes(k)),
};
writeFileSync(`${pkg}.bench/run.json`, `${JSON.stringify(ran, null, 2)}\n`);

const colors: Record<Verdict, 'green' | 'red' | 'dim'> = {
  faster: 'green',
  slower: 'red',
  same: 'dim',
};
const paint = (v: Verdict, text: string) => styleText(colors[v], text);
console.log(`\n${title.replaceAll('`', '')}\n\n${formatTerminal(rows, paint)}\n`);
console.log(`Markdown for the pull request: ${results}/report.md`);
process.exit(run.status ?? 1);

/** Runs the model benchmarks on each side in turns and prints a table per
 *  benchmark file. The exit code: 1 when a case has no numbers or no
 *  ruNNtime row ran. */
function modelAb(): number {
  const src = { A: `${base}/src`, B: `${pkg}src` };
  for (let round = 0; round < rounds; round++) {
    // The sides take turns at running first.
    for (const side of round % 2 === 0 ? (['A', 'B'] as const) : (['B', 'A'] as const)) {
      console.log(`\nRound ${round + 1} of ${rounds}, ${side}`);
      spawnSync(
        'pnpm',
        [
          'exec',
          'vitest',
          'run',
          '--config',
          'bench/models/vitest.config.ts',
          ...benchFiles,
          '-t',
          values.rows,
        ],
        {
          cwd: pkg,
          stdio: 'inherit',
          env: {
            ...process.env,
            RUNNTIME_BENCH_SRC: src[side],
            RUNNTIME_BENCH_OUT: `${roundsDir}/${side}${round}`,
          },
        },
      );
    }
  }

  /** The results of a side's rounds, by the path of their file in a round. */
  const resultsOf = (side: 'A' | 'B') => {
    const byFile = new Map<string, BenchResult[]>();
    for (let round = 0; round < rounds; round++) {
      const dir = `${roundsDir}/${side}${round}`;
      // No directory: the round wrote no result.
      const files = existsSync(dir) ? readdirSync(dir, { recursive: true, encoding: 'utf8' }) : [];
      for (const file of files.filter((f) => f.endsWith('.bench.json'))) {
        const result: unknown = JSON.parse(readFileSync(`${dir}/${file}`, 'utf8'));
        if (isBenchResult(result)) byFile.set(file, [...(byFile.get(file) ?? []), result]);
      }
    }
    return byFile;
  };
  const [a, b] = [resultsOf('A'), resultsOf('B')];
  let complete = true;
  let tables = 0;
  for (const file of new Set([...b.keys(), ...a.keys()])) {
    const model = file.slice(0, -'.bench.json'.length);
    const cases = modelAbCases(a.get(file) ?? [], b.get(file) ?? [], rounds);
    // A file whose rows of other engines alone ran.
    if (cases.length === 0) continue;
    complete &&= cases.every((c) => c.measured);
    const table = formatModelAb(cases);
    const markdown = `${models}/${model}.md`;
    mkdirSync(dirname(markdown), { recursive: true });
    writeFileSync(markdown, `${title}, ${rounds} rounds a side\n\n${table}\n`);
    console.log(`\n${model}. ${title.replaceAll('`', '')}, ${rounds} rounds a side\n\n${table}\n`);
    console.log(`Markdown for the pull request: ${markdown}`);
    tables++;
  }
  if (tables === 0) {
    console.error(
      'no row of ruNNtime ran: -t has to take one, and <file> a benchmark, or the runs failed as printed above',
    );
    return 1;
  }
  return complete ? 0 : 1;
}
