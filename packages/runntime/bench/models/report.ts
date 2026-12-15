/** The report of a model as one HTML page: its benchmark result as bars and
 *  tables, and its parity runs next to the tolerances they are held to. The
 *  page is drawn by a pure function; the ones around it read its inputs and
 *  write it. */
import { existsSync, lstatSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import type { ParityManifest, Threshold } from '../../test/parity/manifest.ts';
import {
  benchResultProblems,
  type BenchComparison,
  type BenchMetric,
  type BenchResult,
  type BenchRow,
} from './result.ts';
import { dayOf } from './write.ts';

/** One parity family of the model. */
export interface ParityFamily {
  manifest: ParityManifest;
  /** The family's table in `.parity/results` and the day the file was
   *  written, when there is one. */
  results?: { table: string; day: string };
}

/** A piece of the page, already HTML. */
class Html {
  readonly text: string;
  constructor(text: string) {
    this.text = text;
  }
}

const ESCAPES: Record<string, string> = {
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;',
};

function htmlOf(value: unknown): string {
  if (value instanceof Html) return value.text;
  if (Array.isArray(value)) return value.map(htmlOf).join('');
  return String(value).replace(/[&<>"']/g, (char) => ESCAPES[char]!);
}

/** HTML with every value escaped but the pieces made by this tag, and the
 *  lists of them. */
function html(strings: TemplateStringsArray, ...values: unknown[]): Html {
  return new Html(strings.reduce((out, string, i) => out + htmlOf(values[i - 1]) + string));
}

/** The columns and rows of a markdown table as the parity harness writes
 *  it, or nothing for a text that is not one. */
function parityTable(markdown: string): { columns: string[]; rows: string[][] } | undefined {
  const cells = (line: string) => line.replace(/^\| ?| ?\|$/g, '').split(' | ');
  const [header, , ...lines] = markdown.trim().split('\n');
  const columns = cells(header ?? '');
  const rows = lines.map(cells);
  if (rows.length === 0 || rows.some((row) => row.length !== columns.length)) return undefined;
  return { columns, rows };
}

const rowName = ({ engine, size, precision }: BenchRow) =>
  [engine, size, precision].filter(Boolean).join(' ');

const printed = (value: number, { digits, unit }: BenchMetric) => value.toFixed(digits) + unit;

/** The rows of a comparison as bars of one metric, the longest the largest
 *  value of a row that passed its check: the numbers of a failed one stand
 *  for a wrong output. A row with no numbers has its reason for a bar. */
function bars(metric: BenchMetric, rows: BenchRow[]): Html {
  const values = rows.map((row) => ('values' in row ? row.values[metric.id]! : 0));
  const most = Math.max(
    ...rows.map((row, i) => ('check' in row && row.check.passed ? values[i]! : 0)),
    0,
  );
  return html`
    <h3>${metric.label} <small>${metric.better} is better</small></h3>
    <div class="bars">
      ${rows.map((row, i) => {
        const name = html`<span>${rowName(row)}</span>`;
        if ('notMeasured' in row) return html`${name}<em>${row.notMeasured}</em><span></span>`;
        const width = most > 0 ? Math.min(values[i]! / most, 1) * 100 : 0;
        const engine = row.engine === 'ruNNtime' ? 'bar ours' : 'bar';
        const kind = row.check.passed ? engine : 'bar failed';
        return html`${name}
          <div><div class="${kind}" style="width: ${width.toFixed(2)}%"></div></div>
          <span>${printed(values[i]!, metric)}${row.check.passed ? '' : ' (check failed)'}</span>`;
      })}
    </div>
  `;
}

/** Every number of a comparison, with the check of each row. */
function numbers({ metrics, rows }: BenchComparison): Html {
  const sized = rows.some((row) => row.size !== undefined);
  return html`
    <table>
      <tr>
        <th>Engine</th>
        ${sized ? html`<th>Size</th>` : ''}
        <th>Precision</th>
        ${metrics.map((metric) => html`<th>${metric.label}</th>`)}
        <th>Output check</th>
      </tr>
      ${rows.map(
        (row) => html`
          <tr>
            <td>${row.engine}</td>
            ${sized ? html`<td>${row.size ?? ''}</td>` : ''}
            <td>${row.precision}</td>
            ${
              'notMeasured' in row
                ? html`<td colspan="${metrics.length + 1}"><em>${row.notMeasured}</em></td>`
                : html`${metrics.map(
                      (metric) => html`<td>${printed(row.values[metric.id]!, metric)}</td>`,
                    )}
                    <td class="${row.check.passed ? 'pass' : 'fail'}">
                      ${row.check.passed ? 'passed' : 'failed'}: ${row.check.what}
                    </td>`
            }
          </tr>
        `,
      )}
    </table>
  `;
}

function comparison(c: BenchComparison): Html {
  return html`
    <section>
      <h2>${c.title}</h2>
      <p class="text">${c.method}</p>
      ${c.note === undefined ? '' : html`<p class="text">${c.note}</p>`}
      ${c.metrics.map((metric) => bars(metric, c.rows))} ${numbers(c)}
    </section>
  `;
}

/** The most a threshold lets its metric be, in words. */
function tolerance({ value, timesNoise, max }: Threshold): string {
  if (timesNoise === undefined) return String(value);
  const noise = timesNoise === 'f16' ? 'the f16 reference noise' : 'the reference noise';
  return `${value} × ${noise}${max === undefined ? '' : `, at most ${max}`}`;
}

/** The table of a family's run turned on its side: a row per measured
 *  column, a column per variant. */
function parityResults(family: string, { table, day }: { table: string; day: string }): Html {
  const parsed = parityTable(table);
  if (!parsed) {
    return html`<p>
      <em>${family}.md in .parity/results is not a table of the parity harness.</em>
    </p>`;
  }
  const { columns, rows } = parsed;
  return html`
    <p>Results as of ${day}, from ${family}.md in .parity/results.</p>
    <table>
      ${columns.map(
        (column, c) => html`
          <tr>
            <th>${column}</th>
            ${rows.map((row) => (c === 0 ? html`<th>${row[c]}</th>` : html`<td>${row[c]}</td>`))}
          </tr>
        `,
      )}
    </table>
  `;
}

function family({ manifest, results }: ParityFamily): Html {
  const { reference, inputs, settings = {}, variants } = manifest;
  return html`
    <section>
      <h3>${manifest.family}</h3>
      <p>
        Against ${reference.repo} at ${reference.revision} in ${reference.dtype}, on ${inputs.count}
        inputs (${inputs.license}): ${inputs.source}.
      </p>
      ${
        Object.keys(settings).length === 0
          ? ''
          : html`<p>
              Settings:
              ${Object.entries(settings)
                .map(([name, value]) => `${name} ${value}`)
                .join(', ')}.
            </p>`
      }
      <table>
        <tr>
          <th>Variant</th>
          <th>Metric</th>
          <th>At most</th>
          <th>Where the limit comes from</th>
          <th>Known issue</th>
        </tr>
        ${variants.flatMap((variant) =>
          [
            ...Object.entries(variant.thresholds),
            ...Object.entries(variant.margins ?? {}).map(
              ([gap, margin]) =>
                [`${gap}, up to which a difference is a near-tie`, margin] as const,
            ),
          ].map(
            ([metric, threshold]) => html`
              <tr>
                <td>${variant.name}</td>
                <td>${metric}</td>
                <td>${tolerance(threshold)}</td>
                <td>${threshold.source}</td>
                <td>${threshold.knownIssue ?? ''}</td>
              </tr>
            `,
          ),
        )}
      </table>
      ${
        results === undefined
          ? html`<p><em>No results: no ${manifest.family}.md in .parity/results.</em></p>`
          : parityResults(manifest.family, results)
      }
    </section>
  `;
}

const STYLE = `
  :root { color-scheme: light dark; --line: #8884; --bar: #8a8a8a; --ours: #2f6fed;
    --failed: #d33; }
  body { font: 15px/1.5 system-ui, sans-serif; max-width: 1100px; margin: 0 auto; padding: 16px; }
  h1 small, h3 small { font-weight: normal; font-size: 0.7em; opacity: 0.7; }
  section { margin-top: 32px; overflow-x: auto; }
  table { border-collapse: collapse; margin: 12px 0; font-size: 13px; }
  th, td { border: 1px solid var(--line); padding: 4px 8px; text-align: left; vertical-align: top; }
  .bars { display: grid; grid-template-columns: max-content 1fr max-content; gap: 6px 12px;
    align-items: center; }
  .bar { height: 14px; min-width: 1px; background: var(--bar); border-radius: 2px; }
  .bar.ours { background: var(--ours); }
  .bar.failed { background: var(--failed); }
  .fail { color: var(--failed); }
  .text { white-space: pre-line; }
`;

/** The page of a model: what was measured and on what, a section per
 *  comparison, and its parity families. */
export function reportHtml(result: BenchResult, parity: ParityFamily[]): string {
  const page = html`<!doctype html>
    <html lang="en">
      <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <meta
          http-equiv="Content-Security-Policy"
          content="default-src 'none'; style-src 'unsafe-inline'"
        />
        <title>${result.model} report</title>
        <style>
          ${new Html(STYLE)}
        </style>
      </head>
      <body>
        <h1>${result.model} <small>${result.date}</small></h1>
        <p>${result.machine}. ${result.browser}.</p>
        <p>
          ${Object.entries(result.engines)
            .map(([engine, version]) => `${engine} ${version}`)
            .join(', ')}.
        </p>
        ${result.comparisons.map(comparison)}
        <section>
          <h2>Parity with the reference</h2>
          ${
            parity.length === 0
              ? html`<p><em>No parity manifest for ${result.model}.</em></p>`
              : parity.map(family)
          }
        </section>
      </body>
    </html>`;
  return `${page.text}\n`;
}

/** The most problems of a result file that are printed. */
const MAX_PROBLEMS = 20;

/** The benchmark result in the file at `path`. Throws, in a line or a few,
 *  for a file that cannot be read or does not hold one. */
export function readBenchResult(path: string): BenchResult {
  let json: unknown;
  try {
    json = JSON.parse(readFileSync(path, 'utf8'));
  } catch {
    throw new Error(`${path} is not a JSON file that can be read`);
  }
  const problems = benchResultProblems(json);
  if (problems.length > 0) {
    const shown = problems.slice(0, MAX_PROBLEMS);
    const more = problems.length - shown.length;
    if (more > 0) shown.push(`and ${more} more`);
    throw new Error(`${path} is not a benchmark result:\n${shown.join('\n')}`);
  }
  return json as BenchResult;
}

const isManifest = (x: unknown): x is ParityManifest =>
  typeof x === 'object' &&
  x !== null &&
  'family' in x &&
  typeof x.family === 'string' &&
  'variants' in x &&
  Array.isArray(x.variants);

/** The parity families of `model` in the package at `pkg`: every manifest
 *  that `manifests`, its `test/zoo/<model>/parity.manifest.ts`, exports,
 *  each with its table in `.parity/results` when there is one. No family
 *  for a model with no such file. `model` is a name the result format
 *  lets through. */
export async function parityFamilies(
  model: string,
  pkg: string,
): Promise<{ manifests: string; families: ParityFamily[] }> {
  const manifests = `${pkg}/test/zoo/${model}/parity.manifest.ts`;
  if (!existsSync(manifests)) return { manifests, families: [] };
  const exported: Record<string, unknown> = await import(pathToFileURL(manifests).href);
  const families = Object.values(exported)
    .filter(isManifest)
    .map((manifest) => {
      const file = `${pkg}/.parity/results/${manifest.family}.md`;
      if (!existsSync(file)) return { manifest };
      const results = { table: readFileSync(file, 'utf8'), day: dayOf(statSync(file).mtime) };
      return { manifest, results };
    });
  return { manifests, families };
}

/** Writes `page` to `path`. Throws for a path that is a link: the page
 *  would land in the file it points at. */
export function writeReport(path: string, page: string): void {
  if (lstatSync(path, { throwIfNoEntry: false })?.isSymbolicLink()) {
    throw new Error(`${path} is a link: give the report a file of its own`);
  }
  writeFileSync(path, page);
}
