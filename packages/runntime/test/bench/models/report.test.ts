import { describe, expect, it } from 'vitest';
import {
  abElsewhere,
  abOtherBase,
  abUnfinished,
  measuredElsewhere,
  reportHtml,
  type HubRepo,
  type KernelAb,
  type KernelChanges,
  type ParityFamily,
  type Weights,
} from '../../../bench/models/report.ts';
import type { BenchResult, BenchRow } from '../../../bench/models/result.ts';
import { AB_CASES, abOf, family, HUB, resultOf } from './reportFixtures.ts';

const passed = { what: 'the text is the reference', passed: true };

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
});
