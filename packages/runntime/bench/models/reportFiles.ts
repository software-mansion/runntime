/** What the report of a model is drawn from, read from where it is: the
 *  benchmark result, the parity manifests and their tables, the Hub's word on
 *  the weights, the diff of the branch and the kernel A/B. And the page,
 *  written. */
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
import type { ParityManifest } from '../../test/parity/manifest.ts';
import type { AbRun, CaseResult, Verdict } from '../stats.ts';
import {
  hubFile,
  SHORT,
  type HubRepo,
  type KernelAb,
  type KernelChanges,
  type ParityFamily,
  type SourceChange,
  type Weights,
  type WeightsFile,
} from './report.ts';
import { benchResultProblems, isFields, type BenchResult } from './result.ts';
import { dayOf } from './write.ts';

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
