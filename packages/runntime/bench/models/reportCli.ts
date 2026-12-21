/** `pnpm --filter runntime bench:report <model>.bench.json [-o <file>.html] [-b <ref>]`:
 *  writes the report of a model from its benchmark result, its parity
 *  manifests in `test/zoo/<model>`, their tables in `.parity/results`, the
 *  sizes and licenses of their weights as the Hugging Face Hub gives them,
 *  the kernels this branch adds or changes since `-b`, the `main` of
 *  `origin` as last fetched unless given, and the kernel A/B `bench:ab` left
 *  in `.bench`.
 *  Without `-o` the page is `<model>.report.html` next to the result. */
import { relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { abElsewhere, abOtherBase, abUnfinished, measuredElsewhere, reportHtml } from './report.ts';
import {
  branchKernelChanges,
  parityFamilies,
  readBenchResult,
  readKernelAb,
  readWeights,
  writeReport,
} from './reportFiles.ts';

const SUFFIX = '.bench.json';
const pkg = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const repo = resolve(pkg, '../..');

/** `text` with no character that drives a terminal: a result file's own
 *  keys and strings are in the messages. */
const printable = (text: string) => text.replace(/[^\P{C}\n]/gu, '?');

try {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      out: { type: 'string', short: 'o' },
      base: { type: 'string', short: 'b', default: 'refs/remotes/origin/main' },
    },
  });
  const [given] = positionals;
  if (positionals.length !== 1 || !given?.endsWith(SUFFIX)) {
    throw new Error(
      `usage: pnpm --filter runntime bench:report <model>${SUFFIX} [-o <file>.html] [-b <ref>]`,
    );
  }
  // pnpm runs the script in the package: a path is from where pnpm was called.
  const from = process.env.INIT_CWD ?? process.cwd();
  const file = resolve(from, given);
  const out = values.out
    ? resolve(from, values.out)
    : `${file.slice(0, -SUFFIX.length)}.report.html`;

  const result = readBenchResult(file);
  const { manifests, families } = await parityFamilies(result.model, pkg);
  if (families.length === 0) console.error(`warning: no parity manifest in ${manifests}`);
  const kernels = branchKernelChanges(repo, relative(repo, pkg), values.base);
  const elsewhere = measuredElsewhere(result, kernels);
  if (elsewhere !== undefined) console.error(printable(`warning: ${elsewhere}`));
  if (kernels.commits === 0) console.error(`warning: no commit since ${kernels.base}`);
  const ab = readKernelAb(pkg);
  if (ab === undefined) console.error('warning: no run.json of bench:ab in .bench');
  for (const warning of ab
    ? [abUnfinished(ab), abElsewhere(ab, kernels), abOtherBase(ab, kernels)]
    : []) {
    if (warning !== undefined) console.error(printable(`warning: ${warning}`));
  }
  const weights = await readWeights(families, pkg);
  for (const hub of weights.repos) {
    if ('notRead' in hub) {
      console.error(printable(`warning: ${hub.repo} not read from the Hub: ${hub.notRead}`));
    }
  }
  writeReport(out, reportHtml(result, families, kernels, weights, ab));
  console.log(`wrote ${out}`);
} catch (err) {
  console.error(printable(err instanceof Error ? err.message : String(err)));
  process.exit(1);
}
