/** The vitest side of a model benchmark: one test per adapter, and the
 *  result handed to the Node side once they are done. Runs in the headless
 *  Chromium page that `pnpm --filter runntime bench:model` opens. */
import { afterAll, beforeAll, describe, it } from 'vitest';
import { commands } from 'vitest/browser';
import type { BenchComparison, BenchRow } from './result.ts';
import {
  benchRow,
  comparisonProblems,
  type BenchAdapter,
  type BenchLimits,
  type ComparisonSpec,
} from './run.ts';

/** Two hours for an adapter's load and passes, a minute for its dispose. */
const LIMITS: BenchLimits = { adapterMs: 7_200_000, disposeMs: 60_000 };

/** The browser's version and the GPU that WebGPU runs on. */
async function browserName(): Promise<string> {
  const version = /Chrome\/(\d+)/.exec(navigator.userAgent)?.[1];
  const gpu = (await navigator.gpu?.requestAdapter())?.info;
  if (!version || !gpu) throw new Error('a model benchmark runs in Chromium with WebGPU');
  return `Chromium ${version}, WebGPU on ${gpu.vendor} ${gpu.architecture}`.trim();
}

/** Starts the benchmark of the model a file is named after: `whisper.bench.ts`
 *  measures `whisper`, and `whisper.bench.json` is written next to it.
 *  `engines` holds the version of every engine measured but ruNNtime, whose
 *  commit is added. Each `comparison` call registers its adapters as tests.
 *  A run that leaves an adapter out, as one filtered with `-t`, keeps the
 *  result file it has. */
export function modelBench(engines: Record<string, string>) {
  // A comparison and the row of each of its adapters, empty until it ran.
  const measured: { comparison: Omit<BenchComparison, 'rows'>; rows: (BenchRow | undefined)[] }[] =
    [];
  let browser: string;

  beforeAll(async () => {
    // First: no adapter runs for a file whose result could not be written.
    await commands.checkBenchFile();
    // Read before the runs: a GPU lost in one of them has no adapter to name.
    browser = await browserName();
  });

  afterAll(async () => {
    const comparisons = measured.map(({ comparison, rows }) => ({
      ...comparison,
      rows: rows.filter((row) => row !== undefined),
    }));
    if (comparisons.some(({ rows }, i) => rows.length < measured[i]!.rows.length)) return;
    await commands.writeBenchResult(browser, engines, comparisons);
  });

  return {
    /** Measures `adapters` one after another under `spec`. Throws, before
     *  anything runs, on a spec or adapters that could not make a result
     *  file. An adapter that throws or fails its check is still a row, and a
     *  failed test. */
    comparison<In, Out>(spec: ComparisonSpec<In, Out>, adapters: BenchAdapter<In, Out>[]): void {
      const problems = comparisonProblems(spec, adapters, { ...engines, ruNNtime: 'this commit' });
      if (problems.length > 0) throw new Error(problems.join('\n'));
      const { title, method, metrics } = spec;
      const rows: (BenchRow | undefined)[] = adapters.map(() => undefined);
      measured.push({ comparison: { title, method, metrics }, rows });

      describe(title, () => {
        adapters.forEach((adapter, i) => {
          const name = [adapter.engine, adapter.size, adapter.precision].filter(Boolean).join(' ');
          it(name, async () => {
            const { row, error } = await benchRow(adapter, spec, LIMITS);
            rows[i] = row;
            if ('notMeasured' in row) throw error;
            if (!row.check.passed) throw new Error(row.check.what);
          });
        });
      });
    },
  };
}
