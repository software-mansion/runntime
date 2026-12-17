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
import {
  abElsewhere,
  abOtherBase,
  abUnfinished,
  branchKernelChanges,
  kernelChanges,
  measuredElsewhere,
  parityFamilies,
  readBenchResult,
  readKernelAb,
  readWeights,
  reportHtml,
  sourceChanges,
  weightsFiles,
  writeReport,
  type KernelAb,
  type HubRepo,
  type KernelChanges,
  type ParityFamily,
  type Weights,
} from '../../../bench/models/report.ts';
import type { BenchResult, BenchRow } from '../../../bench/models/result.ts';
import type { AbRun, CaseResult } from '../../../bench/stats.ts';

const passed = { what: 'the text is the reference', passed: true };

/** A result of one comparison with `rows`, each value printed with one
 *  decimal and ` ms`. */
const resultOf = (rows: BenchRow[], fields: Partial<BenchResult> = {}): BenchResult => ({
  model: 'whisper',
  date: '2026-12-10',
  machine: 'Apple M2 Pro, 16 GB',
  browser: 'Chromium 156, WebGPU on apple metal-3',
  engines: { ruNNtime: '37564006', 'ONNX Runtime': '1.23.0' },
  comparisons: [
    {
      title: 'The model alone',
      method: 'Four clips, the median.',
      metrics: [{ id: 'ms', label: 'Encoder', unit: ' ms', digits: 1, better: 'lower' }],
      rows,
    },
  ],
  ...fields,
});

/** Two columns of a table as the harness writes it, cells of ` / ` and all. */
const TABLE = [
  '| variant | encoder: 1 − cos (mean / p99 / max) | result |',
  '| --- | --- | --- |',
  '| F16 | 3.2e-6 / 7.8e-6 / 7.8e-6 | pass |',
  '| F16, the first conv weight back to front | 4.9e-1 / 5.6e-1 / 5.6e-1 | fails, as it has to |',
  '',
].join('\n');

const family: ParityFamily = {
  manifest: {
    family: 'whisper-tiny',
    reference: { repo: 'openai/whisper-tiny', revision: '169d4a43', dtype: 'f32' },
    inputs: { source: 'LibriSpeech test-clean', license: 'CC BY 4.0', count: 40 },
    settings: { maxSeconds: 30 },
    variants: [
      {
        name: 'F16',
        config: { modelPath: 'whisper-tiny.safetensors' },
        thresholds: {
          tokenMismatches: { value: 0.01, source: 'methodology default' },
          logits: { value: 3, timesNoise: true, source: 'the noise in meta.json' },
          encoder: {
            value: 9,
            timesNoise: 'f16',
            max: 0.001,
            source: 'the f16 noise in meta.json',
            knownIssue: 'conv rounds early',
          },
        },
        margins: { logitGap: { value: 3, timesNoise: 'f16', source: 'the logit gap noise' } },
      },
    ],
  },
  results: { table: TABLE, day: '2026-12-08' },
};

/** The commit the result of `resultOf` is of. */
const HEAD = '375640065f0c4d6f9a3e2b1c7d8e9f0a1b2c3d4e';
/** The commit the branch of `NO_KERNELS` left its base at. */
const FORK = '1b8a3e63a4d2c7f09e5b6a1d3c8f2e7b4a9d0c5e';
const NO_KERNELS: KernelChanges = {
  base: 'main at 1b8a3e63',
  fork: FORK,
  head: HEAD,
  commits: 3,
  core: [],
  routes: [],
  ops: [],
  zoo: [],
};

const NO_WEIGHTS: Weights = { code: 'MIT', files: [], repos: [] };

/** `html` with the space between and around its tags gone. */
const tight = (html: string) => html.replace(/\s*(<[^>]+>)\s*/g, '$1').replace(/\s+/g, ' ');

/** The bar of a row as the page writes it. */
const bar = (name: string, kind: string, width: string, value: string) =>
  `<span>${name}</span><div><div class="${kind}" style="width: ${width}%"></div></div><span>${value}</span>`;

describe('reportHtml', () => {
  it('names the model, the day, the machine, the browser and the engine versions', () => {
    const page = tight(reportHtml(resultOf([]), [], NO_KERNELS, NO_WEIGHTS));
    expect(page).toContain('<title>whisper report</title>');
    expect(page).toContain('<h1>whisper<small>2026-12-10</small></h1>');
    expect(page).toContain('<p>Apple M2 Pro, 16 GB. Chromium 156, WebGPU on apple metal-3.</p>');
    expect(page).toContain('<p>ruNNtime 37564006, ONNX Runtime 1.23.0.</p>');
  });

  it('draws a bar per row, as long as its value against the largest', () => {
    const rows: BenchRow[] = [
      { engine: 'ruNNtime', size: 'tiny', precision: 'f16', values: { ms: 12.34 }, check: passed },
      { engine: 'ONNX Runtime', precision: 'q4', values: { ms: 49.36 }, check: passed },
    ];
    const page = tight(reportHtml(resultOf(rows), [], NO_KERNELS, NO_WEIGHTS));
    expect(page).toContain('<h3>Encoder<small>lower is better</small></h3>');
    // 12.34 / 49.36 is a quarter.
    expect(page).toContain(bar('ruNNtime tiny f16', 'bar ours', '25.00', '12.3 ms'));
    expect(page).toContain(bar('ONNX Runtime q4', 'bar', '100.00', '49.4 ms'));
  });

  it('draws each metric from its own values, in its own unit', () => {
    const result = resultOf([
      { engine: 'ruNNtime', precision: 'f16', values: { ms: 10, rt: 80 }, check: passed },
      { engine: 'ONNX Runtime', precision: 'q4', values: { ms: 40, rt: 20 }, check: passed },
      { engine: 'LiteRT', precision: 'fp32', notMeasured: 'no export' },
    ]);
    result.comparisons[0]!.metrics.push({
      id: 'rt',
      label: '× realtime',
      unit: '×',
      digits: 0,
      better: 'higher',
    });
    const page = tight(reportHtml(result, [], NO_KERNELS, NO_WEIGHTS));
    expect(page).toContain(bar('ruNNtime f16', 'bar ours', '25.00', '10.0 ms'));
    expect(page).toContain('<h3>× realtime<small>higher is better</small></h3>');
    expect(page).toContain(bar('ruNNtime f16', 'bar ours', '100.00', '80×'));
    expect(page).toContain(bar('ONNX Runtime q4', 'bar', '25.00', '20×'));
    expect(page).toContain('<td>10.0 ms</td><td>80×</td><td class="pass">');
    // Over both metrics and the check.
    expect(page).toContain('<td>fp32</td><td colspan="3"><em>no export</em></td>');
  });

  it('scales the bars to the rows that passed their check, and marks the one that failed', () => {
    const rows: BenchRow[] = [
      { engine: 'ruNNtime', precision: 'f16', values: { ms: 20 }, check: passed },
      { engine: 'ONNX Runtime', precision: 'fp32', values: { ms: 40 }, check: passed },
      {
        engine: 'ONNX Runtime',
        precision: 'q4',
        values: { ms: 400 },
        check: { what: 'the text differs', passed: false },
      },
    ];
    const page = tight(reportHtml(resultOf(rows), [], NO_KERNELS, NO_WEIGHTS));
    expect(page).toContain(bar('ruNNtime f16', 'bar ours', '50.00', '20.0 ms'));
    // Longer than the scale: as long as the longest.
    expect(page).toContain(
      bar('ONNX Runtime q4', 'bar failed', '100.00', '400.0 ms (check failed)'),
    );
    expect(page).toContain('<td class="fail">failed: the text differs</td>');
  });

  it.each([
    { name: 'every value is 0', rows: [0, 0] },
    { name: 'no row passed its check', rows: [5] },
  ])('draws bars of no length when $name', ({ rows }) => {
    const page = reportHtml(
      resultOf(
        rows.map((ms, i) => ({
          engine: 'ruNNtime',
          precision: `p${i}`,
          values: { ms },
          check: { what: 'held', passed: rows.length > 1 },
        })),
      ),
      [],
      NO_KERNELS,
      NO_WEIGHTS,
    );
    expect(page.match(/style="width: [^%]+%/g)).toEqual(rows.map(() => 'style="width: 0.00%'));
  });

  it('gives a row with no numbers its reason for a bar', () => {
    const rows: BenchRow[] = [
      { engine: 'ONNX Runtime', precision: 'q4', notMeasured: 'failed: device lost' },
    ];
    const page = tight(reportHtml(resultOf(rows), [], NO_KERNELS, NO_WEIGHTS));
    expect(page).toContain('<span>ONNX Runtime q4</span><em>failed: device lost</em>');
    expect(page).toContain('<td>q4</td><td colspan="2"><em>failed: device lost</em></td>');
  });

  it.each([
    {
      name: 'a size column when a row has a size',
      rows: [
        { engine: 'ruNNtime', size: 'tiny', precision: 'f16', values: { ms: 1 }, check: passed },
        { engine: 'ONNX Runtime', precision: 'q4', values: { ms: 2 }, check: passed },
      ],
      head: '<th>Engine</th><th>Size</th><th>Precision</th>',
      row: '<td>ONNX Runtime</td><td></td><td>q4</td><td>2.0 ms</td><td class="pass">passed: the text is the reference</td>',
    },
    {
      name: 'none when no row has one',
      rows: [{ engine: 'ruNNtime', precision: 'f16', values: { ms: 1 }, check: passed }],
      head: '<th>Engine</th><th>Precision</th>',
      row: '<td>ruNNtime</td><td>f16</td><td>1.0 ms</td>',
    },
  ])('has $name', ({ rows, head, row }) => {
    const page = tight(reportHtml(resultOf(rows), [], NO_KERNELS, NO_WEIGHTS));
    expect(page).toContain(head);
    expect(page).toContain(row);
  });

  it("prints the method and a comparison's note, line breaks kept", () => {
    const result = resultOf([]);
    result.comparisons[0]!.method = 'Four clips.\nThe median.';
    result.comparisons[0]!.note = 'ONNX Runtime has no int8 file.';
    const page = reportHtml(result, [], NO_KERNELS, NO_WEIGHTS);
    expect(page).toContain('<p class="text">Four clips.\nThe median.</p>');
    expect(page).toContain('<p class="text">ONNX Runtime has no int8 file.</p>');
    expect(page).toContain('.text { white-space: pre-line; }');
  });

  it('writes no string of a result, a manifest or a parity table as markup', () => {
    let count = 0;
    /** A text no other field has, that would be a tag and close an attribute. */
    const mark = () => `<x-${count++}>"'&`;
    const result: BenchResult = {
      model: mark(),
      date: mark(),
      machine: mark(),
      browser: mark(),
      engines: { [mark()]: mark() },
      comparisons: [
        {
          title: mark(),
          method: mark(),
          note: mark(),
          metrics: [{ id: 'ms', label: mark(), unit: mark(), digits: 0, better: 'lower' }],
          rows: [
            {
              engine: mark(),
              size: mark(),
              precision: mark(),
              values: { ms: 1 },
              check: { what: mark(), passed: true },
            },
            { engine: mark(), precision: mark(), notMeasured: mark() },
          ],
        },
      ],
    };
    const threshold = { value: 1, source: mark(), knownIssue: mark() };
    const marked: ParityFamily = {
      manifest: {
        family: mark(),
        reference: { repo: mark(), revision: mark(), dtype: 'f32' },
        inputs: { source: mark(), license: mark(), count: 1 },
        settings: { [mark()]: mark() },
        variants: [
          {
            name: mark(),
            config: { modelPath: 'a.safetensors' },
            thresholds: { [mark()]: threshold },
            margins: { [mark()]: threshold },
          },
        ],
      },
      results: {
        table: `| ${mark()} | ${mark()} |\n| --- | --- |\n| ${mark()} | ${mark()} |\n`,
        day: mark(),
      },
    };
    const unreadable = {
      manifest: { ...marked.manifest, family: mark() },
      results: { table: '', day: '' },
    };
    const missing = { manifest: { ...marked.manifest, family: mark() } };
    const kernels: KernelChanges = {
      base: mark(),
      fork: FORK,
      head: HEAD,
      commits: 1,
      core: [{ path: mark(), change: 'moved', from: mark() }],
      routes: [{ path: mark(), change: 'changed' }],
      ops: [{ path: mark(), change: 'added' }],
      zoo: [{ path: mark(), change: 'removed' }],
    };
    const page = reportHtml(result, [marked, unreadable, missing], kernels, NO_WEIGHTS);
    expect(page).not.toContain('<x-');
    // Every mark is on the page, escaped. The threshold's two are there
    // once for the threshold and once for the margin of each family.
    expect(page.match(/&lt;x-\d+&gt;&quot;&#39;&amp;/g)!.length).toBeGreaterThanOrEqual(count);
    for (let i = 0; i < count; i++) expect(page).toContain(`&lt;x-${i}&gt;&quot;&#39;&amp;`);
  });

  it('lets the page load nothing and run no script', () => {
    expect(reportHtml(resultOf([]), [], NO_KERNELS, NO_WEIGHTS)).toContain(
      `content="default-src 'none'; style-src 'unsafe-inline'"`,
    );
  });

  it("states a family's reference, inputs, settings, tolerances and near-tie margins", () => {
    const page = tight(reportHtml(resultOf([]), [family], NO_KERNELS, NO_WEIGHTS));
    expect(page).toContain(
      '<h3>whisper-tiny</h3><p>Against openai/whisper-tiny at 169d4a43 in f32, on 40 inputs (CC BY 4.0): LibriSpeech test-clean.</p><p>Settings: maxSeconds 30.</p>',
    );
    expect(page).toContain(
      '<td>F16</td><td>tokenMismatches</td><td>0.01</td><td>methodology default</td><td></td>',
    );
    expect(page).toContain('<td>logits</td><td>3 × the reference noise</td>');
    expect(page).toContain(
      '<td>encoder</td><td>9 × the f16 reference noise, at most 0.001</td><td>the f16 noise in meta.json</td><td>conv rounds early</td>',
    );
    expect(page).toContain(
      '<td>logitGap, up to which a difference is a near-tie</td><td>3 × the f16 reference noise</td><td>the logit gap noise</td>',
    );
  });

  it('turns the table of a parity run on its side, under the day of its file', () => {
    const page = tight(reportHtml(resultOf([]), [family], NO_KERNELS, NO_WEIGHTS));
    expect(page).toContain(
      '<p>Results as of 2026-12-08, from whisper-tiny.md in .parity/results.</p>',
    );
    expect(page).toContain(
      '<tr><th>variant</th><th>F16</th><th>F16, the first conv weight back to front</th></tr>',
    );
    expect(page).toContain(
      '<tr><th>encoder: 1 − cos (mean / p99 / max)</th><td>3.2e-6 / 7.8e-6 / 7.8e-6</td><td>4.9e-1 / 5.6e-1 / 5.6e-1</td></tr>',
    );
    expect(page).toContain('<tr><th>result</th><td>pass</td><td>fails, as it has to</td></tr>');
  });

  const unreadable = 'whisper-tiny.md in .parity/results is not a table of the parity harness.';
  it.each([
    {
      name: 'a family with no results file',
      parity: [{ manifest: family.manifest }],
      text: 'No results: no whisper-tiny.md in .parity/results.',
    },
    { name: 'a model with no manifest', parity: [], text: 'No parity manifest for whisper.' },
    {
      name: 'a results file with a row of fewer cells',
      parity: [{ ...family, results: { table: '| a | b |\n| --- | --- |\n| 1 |\n', day: '' } }],
      text: unreadable,
    },
    {
      name: 'a results file with no row',
      parity: [{ ...family, results: { table: '| a | b |\n| --- | --- |\n', day: '' } }],
      text: unreadable,
    },
    {
      name: 'an empty results file',
      parity: [{ ...family, results: { table: '', day: '' } }],
      text: unreadable,
    },
  ])('says so for $name', ({ parity, text }) => {
    expect(tight(reportHtml(resultOf([]), parity, NO_KERNELS, NO_WEIGHTS))).toContain(
      `<p><em>${text}</em></p>`,
    );
  });
});

describe('the kernels of a report', () => {
  it('lists the files of each kind with what the branch does to them', () => {
    const page = tight(
      reportHtml(
        resultOf([]),
        [],
        {
          ...NO_KERNELS,
          core: [
            { path: 'src/core/kernels/conv/conv1d.ts', change: 'changed' },
            { path: 'src/core/kernels/gated.ts', change: 'moved', from: 'src/core/kernels/glu.ts' },
            {
              path: 'src/core/kernels/norm.ts',
              change: 'moved and changed',
              from: 'src/core/kernels/rms.ts',
            },
          ],
          routes: [{ path: 'src/core/gpu/dispatch/conv.ts', change: 'changed' }],
          zoo: [{ path: 'src/zoo/whisper/logMel.ts', change: 'added' }],
        },
        NO_WEIGHTS,
      ),
    );
    const head = '<table><tr><th>File</th><th>Change</th></tr>';
    expect(page).toContain(
      '<h2>Kernels and graph ops</h2><p>The files the branch at 37564006 adds, changes, removes or moves in its 3 commits since it left main at 1b8a3e63.</p>',
    );
    expect(page).toContain(
      `<h3>Kernels in core</h3>${head}<tr><td>src/core/kernels/conv/conv1d.ts</td><td>changed</td></tr><tr><td>src/core/kernels/gated.ts</td><td>moved from src/core/kernels/glu.ts</td></tr><tr><td>src/core/kernels/norm.ts</td><td>moved from src/core/kernels/rms.ts and changed</td></tr></table>`,
    );
    expect(page).toContain(
      `<h3>Kernel routing in core</h3>${head}<tr><td>src/core/gpu/dispatch/conv.ts</td><td>changed</td></tr></table>`,
    );
    expect(page).toContain('<h3>Graph ops in core</h3><p><em>None.</em></p>');
    expect(page).toContain(
      `<h3>Kernels kept with a model</h3>${head}<tr><td>src/zoo/whisper/logMel.ts</td><td>added</td></tr></table>`,
    );
  });

  it('counts one commit as one', () => {
    const page = tight(reportHtml(resultOf([]), [], { ...NO_KERNELS, commits: 1 }, NO_WEIGHTS));
    expect(page).toContain('moves in its 1 commit since it left main at 1b8a3e63.</p>');
  });

  it('has no list for a branch with no commit since the base, and says so', () => {
    const page = tight(reportHtml(resultOf([]), [], { ...NO_KERNELS, commits: 0 }, NO_WEIGHTS));
    expect(page).toContain(
      '<h2>Kernels and graph ops</h2><p><em>The branch at 37564006 has no commit since main at 1b8a3e63: no file to list.</em></p></section>',
    );
  });

  describe('measuredElsewhere', () => {
    it('is nothing for a result of the commit the lists are of', () => {
      expect(measuredElsewhere(resultOf([]), NO_KERNELS)).toBeUndefined();
      expect(reportHtml(resultOf([]), [], NO_KERNELS, NO_WEIGHTS)).not.toContain(
        'The benchmark is of',
      );
    });

    it.each<{ name: string; engines: Record<string, string>; of: string }>([
      {
        name: 'another commit',
        engines: { ruNNtime: 'c8617129' },
        of: 'ruNNtime c8617129',
      },
      {
        name: 'the commit with changes on top',
        engines: { ruNNtime: '37564006 with uncommitted changes' },
        of: 'ruNNtime 37564006 with uncommitted changes',
      },
      { name: 'no commit', engines: { 'ONNX Runtime': '1.23.0' }, of: 'no stated ruNNtime commit' },
    ])('says, on the page too, that the result is of $name', ({ engines, of }) => {
      const result = resultOf([], { engines });
      const text = `The benchmark is of ${of}, the lists are of 37564006: they may not be of what was measured.`;
      expect(measuredElsewhere(result, NO_KERNELS)).toBe(text);
      expect(tight(reportHtml(result, [], NO_KERNELS, NO_WEIGHTS))).toContain(
        `<h2>Kernels and graph ops</h2><p><em>${text}</em></p>`,
      );
    });
  });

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

const AB_CASES: CaseResult[] = [
  {
    kernel: 'matmul',
    case: 'gemv 384',
    comparison: { aUs: 12.5, bUs: 12.4, delta: -0.008, noise: 0.03, verdict: 'same' },
    maxAbsDiff: 0,
  },
  {
    kernel: 'matmul',
    case: 'tiled 1500x384',
    comparison: { aUs: 200, bUs: 260, delta: 0.3, noise: 0.05, verdict: 'slower' },
    maxAbsDiff: 0,
  },
  {
    kernel: 'matmul',
    case: 'plain 3x5',
    comparison: { aUs: 40, bUs: 30, delta: -0.25, noise: 0.03, verdict: 'faster' },
    maxAbsDiff: 0.0015,
  },
  { kernel: 'conv', case: 'conv1d', note: 'failed: device lost' },
];

/** A kernel A/B of `AB_CASES` on the commit of `NO_KERNELS`, with the
 *  fields of `run` over it. */
const abOf = (run: Partial<AbRun> = {}, cases = AB_CASES): KernelAb => ({
  run: {
    base: 'main',
    baseCommit: '1b8a3e63',
    head: '37564006',
    dirty: false,
    kernels: ['conv', 'matmul'],
    leftOut: [],
    ...run,
  },
  cases,
  day: '2026-12-11',
});

describe('the kernel A/B of a report', () => {
  const section = (ab?: KernelAb) => {
    const page = tight(reportHtml(resultOf([]), [], NO_KERNELS, NO_WEIGHTS, ab));
    return page.slice(page.indexOf('<h2>Kernel A/B against the base</h2>'));
  };

  it('has every case of the run, with what it is of and how the cases came out', () => {
    const cells = (tag: string, row: string[]) => row.map((c) => `<${tag}>${c}</${tag}>`).join('');
    expect(section(abOf())).toBe(
      [
        '<h2>Kernel A/B against the base</h2>',
        '<p>Results as of 2026-12-11, from .bench: A is main at 1b8a3e63, B is 37564006.',
        ' Kernels run: conv, matmul.</p>',
        '<p>Cases: 4. Slower past the noise: 1. With another output than A: 1.',
        ' Not measured: 1.</p>',
        '<table><tr>',
        cells('th', [
          'kernel',
          'case',
          'A (µs)',
          'B (µs)',
          'Δ',
          'noise',
          'verdict',
          'max abs(A−B)',
        ]),
        '</tr><tr>',
        cells('td', ['matmul', 'gemv 384', '12.5', '12.4', '-0.8%', '±3.0%', 'same', '0']),
        '</tr><tr class="fail">',
        cells('td', ['matmul', 'tiled 1500x384', '200', '260', '+30.0%', '±5.0%', 'slower', '0']),
        '</tr><tr class="fail">',
        cells('td', ['matmul', 'plain 3x5', '40.0', '30.0', '-25.0%', '±3.0%', 'faster', '1.5e-3']),
        '</tr><tr>',
        cells('td', ['conv', 'conv1d', '', '', '', '', 'failed: device lost', '']),
        '</tr></table></section></body></html>',
      ].join(''),
    );
  });

  it('says so when no A/B was run', () => {
    expect(section()).toContain('<p><em>No results: no run.json of bench:ab in .bench.</em></p>');
  });

  it('names the kernels a run left out', () => {
    expect(section(abOf())).not.toContain('Left out');
    expect(section(abOf({ leftOut: ['reduce', 'ssm'] }))).toContain(
      'Kernels run: conv, matmul. Left out with -k: reduce, ssm.</p>',
    );
  });

  describe('abUnfinished', () => {
    it('is nothing for a run with a case of every kernel it ran', () => {
      expect(abUnfinished(abOf())).toBeUndefined();
      expect(section(abOf())).not.toContain('did not finish');
    });

    it.each([
      { name: 'one kernel', cases: AB_CASES.slice(0, 3), missing: 'conv' },
      { name: 'every kernel', cases: [], missing: 'conv, matmul' },
    ])('says, on the page too, that a run left no case of $name', ({ cases, missing }) => {
      const text = `The kernel A/B did not finish: no case of ${missing}. Its numbers do not cover them.`;
      expect(abUnfinished(abOf({}, cases))).toBe(text);
      expect(section(abOf({}, cases))).toContain(
        `<h2>Kernel A/B against the base</h2><p class="fail">${text}</p><p>Results as of`,
      );
    });
  });

  it('writes no string of a run as markup', () => {
    const markup = '<b>&"\'';
    const escaped = '&lt;b&gt;&amp;&quot;&#39;';
    const page = section(
      abOf(
        { base: markup, baseCommit: markup, head: markup, kernels: [markup], leftOut: [markup] },
        [{ kernel: markup, case: markup, note: markup }],
      ),
    );
    expect(page).not.toContain(markup);
    // Ten times: each string once, and each commit again in its warning.
    expect(page.split(escaped)).toHaveLength(11);
  });

  describe('abOtherBase', () => {
    it('is nothing for a run with A at the commit the branch left the base at', () => {
      expect(abOtherBase(abOf(), NO_KERNELS)).toBeUndefined();
      expect(section(abOf())).not.toContain('A of the kernel A/B');
    });

    it('says, on the page too, that A is another commit', () => {
      const run = { baseCommit: '65e316e5' };
      const text =
        'A of the kernel A/B is 65e316e5, the branch left main at 1b8a3e63: a difference may come from changes that are not of this branch.';
      expect(abOtherBase(abOf(run), NO_KERNELS)).toBe(text);
      expect(section(abOf(run))).toContain(
        `<h2>Kernel A/B against the base</h2><p class="fail">${text}</p><p>Results as of`,
      );
    });
  });

  describe('abElsewhere', () => {
    it('is nothing for a run of the commit of the branch', () => {
      expect(abElsewhere(abOf(), NO_KERNELS)).toBeUndefined();
      expect(section(abOf())).not.toContain('The kernel A/B is of');
    });

    it.each([
      { name: 'another commit', run: { head: 'c8617129' }, of: 'c8617129' },
      {
        name: 'the commit with changes on top',
        run: { dirty: true },
        of: '37564006 with uncommitted changes',
      },
    ])('says, on the page too, that the run is of $name', ({ run, of }) => {
      const text = `The kernel A/B is of ${of}, the branch is at 37564006: it may not be of this branch.`;
      expect(abElsewhere(abOf(run), NO_KERNELS)).toBe(text);
      expect(section(abOf(run))).toContain(
        `<h2>Kernel A/B against the base</h2><p class="fail">${text}</p><p>Results as of`,
      );
    });
  });
});

const HUB = 'https://huggingface.co/software-mansion/runntime-whisper/resolve/main';

describe('the weights of a report', () => {
  const section = (weights: Weights) => {
    const page = tight(reportHtml(resultOf([]), [], NO_KERNELS, weights));
    return page.slice(page.indexOf('<h2>Weights and licenses</h2>'), page.indexOf('<h2>Kernels'));
  };
  const row = (cells: string[]) => `<tr>${cells.map((c) => `<td>${c}</td>`).join('')}</tr>`;
  const whisper: HubRepo = {
    repo: 'software-mansion/runntime-whisper',
    revision: 'main',
    commit: '50c213cf94fa6587aabdb8b32c725f45aa1a5c7c',
    license: 'apache-2.0',
    sizes: { 'tiny/f16/model.safetensors': 75_540_168 },
  };

  it('has the license of the code, and says so for a model with no weights file', () => {
    expect(section(NO_WEIGHTS)).toBe(
      [
        '<h2>Weights and licenses</h2>',
        '<p>The code of the library: MIT, as its package.json states.</p>',
        '<p><em>No weights file: no parity variant to name one.</em></p></section><section>',
      ].join(''),
    );
  });

  it.each<{ name: string; url: string; repos: HubRepo[]; cells: string[] }>([
    {
      name: 'the megabytes of a file the Hub lists',
      url: `${HUB}/tiny/f16/model.safetensors`,
      repos: [whisper],
      cells: ['software-mansion/runntime-whisper at main', 'tiny/f16/model.safetensors', '75.5 MB'],
    },
    {
      name: 'that a file is not among those the Hub lists',
      url: `${HUB}/tiny/q4/model.safetensors`,
      repos: [whisper],
      cells: [
        'software-mansion/runntime-whisper at main',
        'tiny/q4/model.safetensors',
        'not in the repository',
      ],
    },
    {
      name: 'no size from the file list of another revision',
      url: `${HUB.replace('main', 'e0d9ccd2')}/tiny/f16/model.safetensors`,
      repos: [whisper],
      cells: [
        'software-mansion/runntime-whisper at e0d9ccd2',
        'tiny/f16/model.safetensors',
        'not read',
      ],
    },
    {
      name: 'that the repository was not read',
      url: `${HUB}/tiny/f16/model.safetensors`,
      repos: [{ repo: whisper.repo, revision: 'main', notRead: 'HTTP 404' }],
      cells: [
        'software-mansion/runntime-whisper at main',
        'tiny/f16/model.safetensors',
        'not read',
      ],
    },
    {
      name: 'that a file is not on the Hub',
      url: 'whisper-tiny.safetensors',
      repos: [],
      cells: ['', 'whisper-tiny.safetensors', 'not a file on the Hub'],
    },
    {
      name: 'that a file under another address of the Hub is not one of its repositories',
      url: 'https://huggingface.co/api/models/a/b/resolve/main/x',
      repos: [],
      cells: ['', 'https://huggingface.co/api/models/a/b/resolve/main/x', 'not a file on the Hub'],
    },
  ])('gives a weights file $name', ({ url, repos, cells }) => {
    const files = [{ family: 'whisper-tiny', variant: 'F16', url }];
    expect(section({ code: 'MIT', files, repos })).toContain(
      `<th>File</th><th>Size</th></tr>${row(['whisper-tiny', 'F16', ...cells])}</table>`,
    );
  });

  it('has the license of each repository, or that it states none or was not read', () => {
    const files = [{ family: 'whisper-tiny', variant: 'F16', url: `${HUB}/x` }];
    const repos: HubRepo[] = [
      whisper,
      { repo: 'software-mansion/Reverb-TTS', revision: 'main', commit: 'e0d9ccd2', sizes: {} },
      { repo: 'software-mansion/versorMT-EU10', revision: 'main', notRead: 'HTTP 404' },
    ];
    expect(section({ code: 'MIT', files, repos })).toContain(
      [
        '<table><tr><th>Repository</th><th>Commit</th><th>License on the Hub</th></tr>',
        row(['software-mansion/runntime-whisper at main', '50c213cf', 'apache-2.0']),
        row(['software-mansion/Reverb-TTS at main', 'e0d9ccd2', '<em>none stated</em>']),
        row(['software-mansion/versorMT-EU10 at main', '', '<em>not read: HTTP 404</em>']),
        '</table></section>',
      ].join(''),
    );
  });

  it('reads no size from a file named like a part of every object', () => {
    const files = [{ family: 'f', variant: 'v', url: `${HUB}/constructor` }];
    expect(section({ code: 'MIT', files, repos: [whisper] })).toContain('not in the repository');
  });

  it('writes no string of the weights as markup', () => {
    const markup = '<b>&"\'';
    const page = section({
      code: markup,
      files: [{ family: markup, variant: markup, url: markup }],
      repos: [
        { repo: markup, revision: markup, commit: markup, license: markup, sizes: {} },
        { repo: markup, revision: markup, notRead: markup },
      ],
    });
    expect(page).not.toContain(markup);
    // Eleven times: the code, 3 for the file, 4 for the repository that was
    // read and 3 for the one that was not.
    expect(page.split('&lt;b&gt;&amp;&quot;&#39;')).toHaveLength(12);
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
