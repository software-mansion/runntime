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
import { afterAll, describe, expect, it } from 'vitest';
import {
  parityFamilies,
  readBenchResult,
  reportHtml,
  writeReport,
  type ParityFamily,
} from '../../../bench/models/report.ts';
import type { BenchResult, BenchRow } from '../../../bench/models/result.ts';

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

/** `html` with the space between and around its tags gone. */
const tight = (html: string) => html.replace(/\s*(<[^>]+>)\s*/g, '$1').replace(/\s+/g, ' ');

/** The bar of a row as the page writes it. */
const bar = (name: string, kind: string, width: string, value: string) =>
  `<span>${name}</span><div><div class="${kind}" style="width: ${width}%"></div></div><span>${value}</span>`;

describe('reportHtml', () => {
  it('names the model, the day, the machine, the browser and the engine versions', () => {
    const page = tight(reportHtml(resultOf([]), []));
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
    const page = tight(reportHtml(resultOf(rows), []));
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
    const page = tight(reportHtml(result, []));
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
    const page = tight(reportHtml(resultOf(rows), []));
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
    );
    expect(page.match(/style="width: [^%]+%/g)).toEqual(rows.map(() => 'style="width: 0.00%'));
  });

  it('gives a row with no numbers its reason for a bar', () => {
    const rows: BenchRow[] = [
      { engine: 'ONNX Runtime', precision: 'q4', notMeasured: 'failed: device lost' },
    ];
    const page = tight(reportHtml(resultOf(rows), []));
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
    const page = tight(reportHtml(resultOf(rows), []));
    expect(page).toContain(head);
    expect(page).toContain(row);
  });

  it("prints the method and a comparison's note, line breaks kept", () => {
    const result = resultOf([]);
    result.comparisons[0]!.method = 'Four clips.\nThe median.';
    result.comparisons[0]!.note = 'ONNX Runtime has no int8 file.';
    const page = reportHtml(result, []);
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
    const page = reportHtml(result, [marked, unreadable, missing]);
    expect(page).not.toContain('<x-');
    // Every mark is on the page, escaped. The threshold's two are there
    // once for the threshold and once for the margin of each family.
    expect(page.match(/&lt;x-\d+&gt;&quot;&#39;&amp;/g)!.length).toBeGreaterThanOrEqual(count);
    for (let i = 0; i < count; i++) expect(page).toContain(`&lt;x-${i}&gt;&quot;&#39;&amp;`);
  });

  it('lets the page load nothing and run no script', () => {
    expect(reportHtml(resultOf([]), [])).toContain(
      `content="default-src 'none'; style-src 'unsafe-inline'"`,
    );
  });

  it("states a family's reference, inputs, settings, tolerances and near-tie margins", () => {
    const page = tight(reportHtml(resultOf([]), [family]));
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
    const page = tight(reportHtml(resultOf([]), [family]));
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
    expect(tight(reportHtml(resultOf([]), parity))).toContain(`<p><em>${text}</em></p>`);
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
