/** The vitest side of a model benchmark: one test per adapter, and the
 *  result handed to the Node side once they are done. Runs in the headless
 *  Chromium page that `pnpm --filter runntime bench:model` opens. */
import { afterAll, beforeAll, describe, it } from 'vitest';
import { commands } from 'vitest/browser';
import {
  benchRow,
  comparisonProblems,
  rowName,
  type BenchAdapter,
  type BenchLimits,
  type ComparisonSpec,
  type RunComparison,
  type RunRow,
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
 *  A run that leaves an adapter out, as one filtered with `-t`, puts the rows
 *  it ran in the result file that is there, under the conditions of
 *  `writeBenchResult`. */
export function modelBench(engines: Record<string, string>) {
  // The row of an adapter is only named until it ran.
  const measured: RunComparison[] = [];
  let browser: string | undefined;

  beforeAll(async () => {
    // First: no adapter runs for a file whose result could not be written.
    await commands.checkBenchFile();
    // Read before the runs: a GPU lost in one of them has no adapter to name.
    browser = await browserName();
  });

  afterAll(async () => {
    // No browser name: nothing ran.
    if (browser === undefined) return;
    await commands.writeBenchResult(browser, engines, measured);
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
      const rows: RunRow[] = adapters.map((adapter) => ({ ...rowName(adapter), leftOut: true }));
      measured.push({ title, method, metrics, rows });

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
