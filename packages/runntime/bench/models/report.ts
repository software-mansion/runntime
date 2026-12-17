/** The report of a model as one HTML page: its benchmark result as bars and
 *  tables, its parity runs next to the tolerances they are held to, its
 *  weights files with their sizes and licenses, the kernels and graph ops its
 *  branch adds or changes, and the kernel A/B of the branch. The page is
 *  drawn by a pure function; the ones around it read its inputs and write
 *  it. */
import { spawnSync } from 'node:child_process';
import {
  existsSync,
  lstatSync,
  readdirSync,
  readFileSync,
  realpathSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { pathToFileURL } from 'node:url';
import type { ParityManifest, Threshold } from '../../test/parity/manifest.ts';
import { caseCells, HEADER, type AbRun, type CaseResult, type Verdict } from '../stats.ts';
import {
  benchResultProblems,
  isFields,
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

/** One file of the library that a branch adds, changes, removes or moves. */
export interface SourceChange {
  /** The path in the package, like `src/core/kernels/conv/conv1d.ts`. */
  path: string;
  change: 'added' | 'changed' | 'removed' | 'moved' | 'moved and changed';
  /** Where a moved file was. */
  from?: string;
}

/** What a branch does to the kernels and graph ops, against its base. A
 *  file moved out of a list's directory is in the list too. */
export interface KernelChanges {
  /** The base, as it was named, and the commit the branch left it at. */
  base: string;
  /** The commit the branch left the base at. */
  fork: string;
  /** The commit of the branch. */
  head: string;
  /** How many commits the branch has since the base: 0 has no file to list. */
  commits: number;
  /** Files of `src/core/kernels`. */
  core: SourceChange[];
  /** Files of `src/core/gpu/dispatch`: which kernel an op runs. */
  routes: SourceChange[];
  /** Files of `src/core/graph/ops`. */
  ops: SourceChange[];
  /** Kernel files of `src/zoo`: the kernels kept with a model. */
  zoo: SourceChange[];
}

/** A kernel A/B run, as `bench:ab` writes it to `.bench`. */
export interface KernelAb {
  /** What was compared. */
  run: AbRun;
  /** The cases of every kernel that ran. */
  cases: CaseResult[];
  /** The day of the run. */
  day: string;
}

/** One weights file a parity variant loads. */
export interface WeightsFile {
  /** The parity family of the variant. */
  family: string;
  /** The variant's name, like `F16`. */
  variant: string;
  /** The URL the variant loads it from. */
  url: string;
}

/** A Hugging Face Hub repository at one revision: its license and file
 *  sizes, or why they were not read. */
export type HubRepo = {
  /** Like `software-mansion/runntime-whisper`. */
  repo: string;
  /** The branch or commit the files are loaded at. */
  revision: string;
} & (
  | {
      /** The commit the revision is at. */
      commit: string;
      /** The license on its model card. For `other`, the name the card
       *  gives follows. */
      license?: string;
      /** The bytes of each file, by its path in the repository. */
      sizes: Record<string, number>;
    }
  | {
      /** Why the Hub's answer could not be read. */
      notRead: string;
    }
);

/** The weights files of a model and the licenses of weights and code. */
export interface Weights {
  /** The license of the library, from its `package.json`. */
  code: string;
  /** The weights file of every parity variant. */
  files: WeightsFile[];
  /** The Hub repositories the files are in. */
  repos: HubRepo[];
}

/** The characters a commit is printed with. */
const SHORT = 8;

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

function changes(title: string, files: SourceChange[]): Html {
  return html`
    <h3>${title}</h3>
    ${
      files.length === 0
        ? html`<p><em>None.</em></p>`
        : html`<table>
            <tr>
              <th>File</th>
              <th>Change</th>
            </tr>
            ${files.map(
              ({ path, change, from }) => html`
                <tr>
                  <td>${path}</td>
                  <td>
                    ${from === undefined ? change : change.replace('moved', `moved from ${from}`)}
                  </td>
                </tr>
              `,
            )}
          </table>`
    }
  `;
}

/** Why the lists of `branch` may not be of what `result` measured, when
 *  the result is not of the branch's commit. */
export function measuredElsewhere(result: BenchResult, branch: KernelChanges): string | undefined {
  const measured = result.engines.ruNNtime;
  if (measured !== undefined && branch.head.startsWith(measured)) return undefined;
  const of = measured === undefined ? 'no stated ruNNtime commit' : `ruNNtime ${measured}`;
  return `The benchmark is of ${of}, the lists are of ${branch.head.slice(0, SHORT)}: they may not be of what was measured.`;
}

function kernels(result: BenchResult, branch: KernelChanges): Html {
  const { base, head, commits, core, routes, ops, zoo } = branch;
  const elsewhere = measuredElsewhere(result, branch);
  const at = head.slice(0, SHORT);
  return html`
    <section>
      <h2>Kernels and graph ops</h2>
      ${elsewhere === undefined ? '' : html`<p><em>${elsewhere}</em></p>`}
      ${
        commits === 0
          ? html`<p><em>The branch at ${at} has no commit since ${base}: no file to list.</em></p>`
          : html`<p>
                The files the branch at ${at} adds, changes, removes or moves in its
                ${commits === 1 ? '1 commit' : `${commits} commits`} since it left ${base}.
              </p>
              ${changes('Kernels in core', core)} ${changes('Kernel routing in core', routes)}
              ${changes('Graph ops in core', ops)} ${changes('Kernels kept with a model', zoo)}`
      }
    </section>
  `;
}

/** The commit a kernel A/B ran on, marked when it had changes on top. */
const abHead = ({ head, dirty }: AbRun) => head + (dirty ? ' with uncommitted changes' : '');

/** The warning for a kernel A/B that did not finish: a kernel that ran has
 *  no case. */
export function abUnfinished({ run, cases }: KernelAb): string | undefined {
  const missing = run.kernels.filter((kernel) => !cases.some((c) => c.kernel === kernel));
  if (missing.length === 0) return undefined;
  return `The kernel A/B did not finish: no case of ${missing.join(', ')}. Its numbers do not cover them.`;
}

/** Why the kernel A/B may not be of `branch`, when it is not of the
 *  branch's commit as committed. */
export function abElsewhere({ run }: KernelAb, branch: KernelChanges): string | undefined {
  if (!run.dirty && branch.head.startsWith(run.head)) return undefined;
  return `The kernel A/B is of ${abHead(run)}, the branch is at ${branch.head.slice(0, SHORT)}: it may not be of this branch.`;
}

/** The warning for a kernel A/B whose A is not the commit the branch left
 *  the base at: A then has other changes than the branch's. */
export function abOtherBase({ run }: KernelAb, branch: KernelChanges): string | undefined {
  if (branch.fork.startsWith(run.baseCommit)) return undefined;
  return `A of the kernel A/B is ${run.baseCommit}, the branch left ${branch.base}: a difference may come from changes that are not of this branch.`;
}

function kernelAb(ab: KernelAb | undefined, branch: KernelChanges): Html {
  if (ab === undefined) {
    return html`
      <section>
        <h2>Kernel A/B against the base</h2>
        <p><em>No results: no run.json of bench:ab in .bench.</em></p>
      </section>
    `;
  }
  const { run, cases, day } = ab;
  const warnings = [abUnfinished(ab), abElsewhere(ab, branch), abOtherBase(ab, branch)].filter(
    (w) => w !== undefined,
  );
  const slower = cases.filter((c) => c.comparison?.verdict === 'slower');
  const differing = cases.filter((c) => c.comparison && c.maxAbsDiff !== 0);
  const marked = new Set([...slower, ...differing]);
  const unmeasured = cases.filter((c) => !c.comparison);
  return html`
    <section>
      <h2>Kernel A/B against the base</h2>
      ${warnings.map((warning) => html`<p class="fail">${warning}</p>`)}
      <p>
        Results as of ${day}, from .bench: A is ${run.base} at ${run.baseCommit}, B is
        ${abHead(run)}. Kernels run: ${run.kernels.join(', ')}.
        ${run.leftOut.length === 0 ? '' : `Left out with -k: ${run.leftOut.join(', ')}.`}
      </p>
      <p>
        Cases: ${cases.length}. Slower past the noise: ${slower.length}. With another output than A:
        ${differing.length}. Not measured: ${unmeasured.length}.
      </p>
      <table>
        <tr>
          ${HEADER.map((column) => html`<th>${column}</th>`)}
        </tr>
        ${cases.map(
          (c) => html`
            <tr${marked.has(c) ? new Html(' class="fail"') : ''}>
              ${caseCells(c).map((cell) => html`<td>${cell}</td>`)}
            </tr>
          `,
        )}
      </table>
    </section>
  `;
}

/** The URL of a Hub file: repository, revision and path. */
const HUB_FILE = /^https:\/\/huggingface\.co\/([\w.-]+\/[\w.-]+)\/resolve\/([\w.-]+)\/(.+)$/;

/** The repository, revision and path of a Hub file URL, or nothing for
 *  another URL. */
function hubFile(url: string): { repo: string; revision: string; path: string } | undefined {
  const [, repo, revision, path] = HUB_FILE.exec(url) ?? [];
  return repo && revision && path ? { repo, revision, path } : undefined;
}

/** Bytes in a megabyte, the unit a file size is printed in. */
const BYTES_PER_MB = 1e6;

/** The repository, path and size cells of a weights file's row. */
function weightsCells(url: string, repos: HubRepo[]): [repo: string, file: string, size: string] {
  const at = hubFile(url);
  if (!at) return ['', url, 'not a file on the Hub'];
  const hub = repos.find((r) => r.repo === at.repo && r.revision === at.revision);
  const name = `${at.repo} at ${at.revision}`;
  if (!hub || 'notRead' in hub) return [name, at.path, 'not read'];
  if (!Object.hasOwn(hub.sizes, at.path)) return [name, at.path, 'not in the repository'];
  return [name, at.path, `${(hub.sizes[at.path]! / BYTES_PER_MB).toFixed(1)} MB`];
}

function weightsAndLicenses({ code, files, repos }: Weights): Html {
  return html`
    <section>
      <h2>Weights and licenses</h2>
      <p>The code of the library: ${code}, as its package.json states.</p>
      ${
        files.length === 0
          ? html`<p><em>No weights file: no parity variant to name one.</em></p>`
          : html`<table>
                <tr>
                  <th>Family</th>
                  <th>Variant</th>
                  <th>Repository</th>
                  <th>File</th>
                  <th>Size</th>
                </tr>
                ${files.map(
                  ({ family, variant, url }) => html`
                    <tr>
                      <td>${family}</td>
                      <td>${variant}</td>
                      ${weightsCells(url, repos).map((cell) => html`<td>${cell}</td>`)}
                    </tr>
                  `,
                )}
              </table>
              <table>
                <tr>
                  <th>Repository</th>
                  <th>Commit</th>
                  <th>License on the Hub</th>
                </tr>
                ${repos.map(
                  (hub) => html`
                    <tr>
                      <td>${hub.repo} at ${hub.revision}</td>
                      <td>${'notRead' in hub ? '' : hub.commit.slice(0, SHORT)}</td>
                      <td>
                        ${
                          'notRead' in hub
                            ? html`<em>not read: ${hub.notRead}</em>`
                            : (hub.license ?? html`<em>none stated</em>`)
                        }
                      </td>
                    </tr>
                  `,
                )}
              </table>`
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
 *  comparison, its parity families, its weights and licenses, the kernels of
 *  its branch and the kernel A/B, when one was run. */
export function reportHtml(
  result: BenchResult,
  parity: ParityFamily[],
  branch: KernelChanges,
  weights: Weights,
  ab?: KernelAb,
): string {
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
        ${weightsAndLicenses(weights)} ${kernels(result, branch)} ${kernelAb(ab, branch)}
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

/** The extension of a weights file. */
const WEIGHTS_SUFFIX = '.safetensors';

/** The weights files of the variants of `parity`: every safetensors file
 *  in a variant's `models` entry, under any field. */
export function weightsFiles(parity: ParityFamily[]): WeightsFile[] {
  return parity.flatMap(({ manifest }) =>
    manifest.variants.flatMap(({ name, config }) =>
      Object.values(config)
        .filter((value) => typeof value === 'string' && value.endsWith(WEIGHTS_SUFFIX))
        .map((url) => ({ family: manifest.family, variant: name, url })),
    ),
  );
}

const isVerdict = (x: unknown): x is Verdict => x === 'faster' || x === 'slower' || x === 'same';

/** `x` as a list of strings, or nothing when it is not one. */
const namesOf = (x: unknown): string[] | undefined =>
  Array.isArray(x) && x.every((name): name is string => typeof name === 'string') ? x : undefined;

/** `x` as the description of a kernel A/B run, or nothing when it is not
 *  one. */
function abRun(x: unknown): AbRun | undefined {
  if (!isFields(x)) return undefined;
  const { base, baseCommit, head, dirty } = x;
  const kernels = namesOf(x.kernels);
  const leftOut = namesOf(x.leftOut);
  if (typeof base !== 'string' || typeof baseCommit !== 'string') return undefined;
  if (typeof head !== 'string' || typeof dirty !== 'boolean') return undefined;
  if (kernels === undefined || leftOut === undefined) return undefined;
  return { base, baseCommit, head, dirty, kernels, leftOut };
}

/** `x` as one case of a kernel A/B, or nothing when it is not one. */
function abCase(x: unknown): CaseResult | undefined {
  if (!isFields(x) || typeof x.kernel !== 'string' || typeof x.case !== 'string') return undefined;
  const { kernel, case: name, note, comparison, maxAbsDiff } = x;
  if (typeof note === 'string') return { kernel, case: name, note };
  if (!isFields(comparison)) return undefined;
  const { aUs, bUs, delta, noise, verdict } = comparison;
  if (typeof aUs !== 'number' || typeof bUs !== 'number') return undefined;
  if (typeof delta !== 'number' || typeof noise !== 'number' || !isVerdict(verdict)) {
    return undefined;
  }
  // JSON has no Infinity: `bench:ab` writes it as null.
  const diff = maxAbsDiff === null ? Infinity : maxAbsDiff;
  if (typeof diff !== 'number') return undefined;
  return { kernel, case: name, comparison: { aUs, bUs, delta, noise, verdict }, maxAbsDiff: diff };
}

/** The kernel A/B in `.bench` of the package at `pkg`, or nothing without
 *  a `run.json`. Throws when a file there is not one `bench:ab` writes. */
export function readKernelAb(pkg: string): KernelAb | undefined {
  const file = `${pkg}/.bench/run.json`;
  if (!existsSync(file)) return undefined;
  const read = <T>(path: string, as: (json: unknown) => T | undefined): T => {
    let json: unknown;
    try {
      json = JSON.parse(readFileSync(path, 'utf8'));
    } catch {
      throw new Error(`${path} is not a JSON file that can be read`);
    }
    const held = as(json);
    if (held === undefined) throw new Error(`${path} is not a file of bench:ab`);
    return held;
  };
  const results = `${pkg}/.bench/results`;
  // A run that stops before its first kernel has no results directory.
  const cases = (existsSync(results) ? readdirSync(results) : [])
    .filter((name) => name.endsWith('.json'))
    .sort()
    .flatMap((name) =>
      read(`${results}/${name}`, (json) => {
        const rows = Array.isArray(json) ? json.map(abCase) : [undefined];
        return rows.every((row) => row !== undefined) ? rows : undefined;
      }),
    );
  return { run: read(file, abRun), cases, day: dayOf(statSync(file).mtime) };
}

/** Whether `x` is a whole number of bytes, 0 or more. */
const isBytes = (x: unknown): x is number => Number.isSafeInteger(x) && Number(x) >= 0;

/** Timeout of one Hub request, in ms. */
const HUB_TIMEOUT_MS = 20_000;

/** The commit, license and file sizes of `repo` at `revision`, from one
 *  request to the Hub. Never throws: a failed request is the reason. */
async function hubRepo(repo: string, revision: string): Promise<HubRepo> {
  const notRead = (why: string): HubRepo => ({ repo, revision, notRead: why });
  try {
    const answer = await fetch(
      `https://huggingface.co/api/models/${repo}/revision/${revision}?blobs=true`,
      { signal: AbortSignal.timeout(HUB_TIMEOUT_MS) },
    );
    // The Hub answers 401 for a private repository and for a missing one.
    if (answer.status === 401) return notRead('HTTP 401: private, or no such repository');
    if (!answer.ok) return notRead(`HTTP ${answer.status}`);
    const json: unknown = await answer.json();
    if (!isFields(json) || !Array.isArray(json.siblings) || typeof json.sha !== 'string') {
      return notRead('not a model of the Hub');
    }
    const sizes = Object.fromEntries(
      json.siblings.flatMap((file: unknown) =>
        isFields(file) && typeof file.rfilename === 'string' && isBytes(file.size)
          ? [[file.rfilename, file.size]]
          : [],
      ),
    );
    const card = isFields(json.cardData) ? json.cardData : {};
    if (typeof card.license !== 'string') return { repo, revision, commit: json.sha, sizes };
    const named = card.license === 'other' && typeof card.license_name === 'string';
    const license = named ? `other: ${String(card.license_name)}` : card.license;
    return { repo, revision, commit: json.sha, license, sizes };
  } catch (err) {
    return notRead(err instanceof Error ? err.message : String(err));
  }
}

/** The weights files of `parity`, their Hub repositories and the license
 *  of the package at `pkg`. Each repository and revision is one request. A
 *  repository that cannot be read stays in the list, with the reason. Throws
 *  when the package states no license. */
export async function readWeights(parity: ParityFamily[], pkg: string): Promise<Weights> {
  const stated: unknown = JSON.parse(readFileSync(`${pkg}/package.json`, 'utf8'));
  if (!isFields(stated) || typeof stated.license !== 'string') {
    throw new Error(`${pkg}/package.json states no license`);
  }
  const files = weightsFiles(parity);
  const asked = new Map(
    files.flatMap(({ url }) => {
      const at = hubFile(url);
      return at ? [[`${at.repo} ${at.revision}`, at]] : [];
    }),
  );
  const repos = await Promise.all(
    [...asked.values()].map(({ repo, revision }) => hubRepo(repo, revision)),
  );
  return { code: stated.license, files, repos };
}

/** Writes `page` to `path`. Throws for a path that is a link: the page
 *  would land in the file it points at. */
export function writeReport(path: string, page: string): void {
  if (lstatSync(path, { throwIfNoEntry: false })?.isSymbolicLink()) {
    throw new Error(`${path} is a link: give the report a file of its own`);
  }
  writeFileSync(path, page);
}

const CHANGES: Record<string, SourceChange['change']> = {
  A: 'added',
  M: 'changed',
  T: 'changed',
  D: 'removed',
  // A move is `R` and how much of the file is the same, of 100.
  R100: 'moved',
  R: 'moved and changed',
};

/** The files of a `git diff --name-status -z -M` of the `src` of the package
 *  at `pkg`, each with its path in the package. */
export function sourceChanges(diff: string, pkg: string): SourceChange[] {
  const inPackage = (path: string) => path.slice(`${pkg}/`.length);
  const fields = diff.split('\0');
  const out: SourceChange[] = [];
  for (let i = 0; i + 1 < fields.length;) {
    const status = fields[i++]!;
    const change = CHANGES[status] ?? CHANGES[status[0]!];
    if (!change) throw new Error(`git diff gave a status of ${status}`);
    // A move has two paths: where the file was and where it is.
    const from = status.startsWith('R') ? inPackage(fields[i++]!) : undefined;
    const path = inPackage(fields[i++]!);
    out.push(from === undefined ? { path, change } : { path, change, from });
  }
  return out;
}

/** The directive a kernel file carries. */
const USE_GPU = /^[ \t]*(['"])use gpu\1/m;

/** `files` sorted into the kernels, routing and graph ops of core and the
 *  kernel files of the zoo. `texts` reads a file on each side of the diff it
 *  is on: a zoo file is a kernel file when either carries the directive. */
export function kernelChanges(
  files: SourceChange[],
  texts: (file: SourceChange) => string[],
): Pick<KernelChanges, 'core' | 'routes' | 'ops' | 'zoo'> {
  const under = (dir: string) =>
    files.filter((file) => file.path.startsWith(dir) || file.from?.startsWith(dir));
  return {
    core: under('src/core/kernels/'),
    routes: under('src/core/gpu/dispatch/'),
    ops: under('src/core/graph/ops/'),
    zoo: under('src/zoo/').filter((file) => texts(file).some((text) => USE_GPU.test(text))),
  };
}

/** What `HEAD` of the repo at `repo` does to the kernels and graph ops of
 *  its package at `pkg`, a path in the repo, since it left `base`. Throws
 *  for a `repo` that is not the top of a repository and for a `base` that is
 *  no commit, shares no commit with the branch or was left at several. */
export function branchKernelChanges(repo: string, pkg: string, base: string): KernelChanges {
  // In git's own words, and without the variables that point it at another
  // repository than `repo`.
  const env = {
    ...Object.fromEntries(Object.entries(process.env).filter(([name]) => !name.startsWith('GIT_'))),
    LC_ALL: 'C',
  };
  const run = (...args: string[]) => {
    const done = spawnSync('git', args, { cwd: repo, env, encoding: 'utf8', maxBuffer: 2 ** 28 });
    if (done.error) throw new Error(`git ${args[0]} did not finish: ${done.error.message}`);
    return done;
  };
  /** The output of a git command that has to go through. */
  const git = (...args: string[]) => {
    const { status, stdout, stderr } = run(...args);
    if (status === 0) return stdout;
    const [said] = stderr.trim().split('\n');
    throw new Error(`git ${args[0]} exited with ${status}${said ? `: ${said}` : ''}`);
  };

  // A directory inside another repository would be read as that one.
  if (realpathSync(git('rev-parse', '--show-toplevel').trim()) !== realpathSync(repo)) {
    throw new Error(`${repo} is not the top of a git repository`);
  }
  const head = git('rev-parse', 'HEAD').trim();
  // Checked as a commit first: a base is a word from the command line.
  const named = run('rev-parse', '--verify', '--quiet', '--end-of-options', `${base}^{commit}`);
  if (named.status !== 0) throw new Error(`${base} is not a commit of this repository`);
  const forks = run('merge-base', '--all', named.stdout.trim(), head);
  const [fork, ...others] = forks.stdout.trim().split('\n');
  if (forks.status !== 0 || !fork) {
    throw new Error(`this branch and ${base} share no commit in this clone`);
  }
  if (others.length > 0) {
    throw new Error(`this branch left ${base} at more than one commit: name one with -b`);
  }

  const diff = git('diff', '--name-status', '-z', '-M', fork, head, '--', `${pkg}/src`);
  const show = (commit: string, path: string) => git('show', `${commit}:${pkg}/${path}`);
  const sorted = kernelChanges(sourceChanges(diff, pkg), ({ path, change, from }) => [
    ...(change === 'added' ? [] : [show(fork, from ?? path)]),
    ...(change === 'removed' ? [] : [show(head, path)]),
  ]);
  return {
    // A remote's branch by the name it is known by.
    base: `${base.replace(/^refs\/remotes\//, '')} at ${fork.slice(0, SHORT)}`,
    fork,
    head,
    commits: Number(git('rev-list', '--count', `${fork}..${head}`)),
    ...sorted,
  };
}
