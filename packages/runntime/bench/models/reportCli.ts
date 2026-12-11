/** `pnpm --filter runntime bench:report <model>.bench.json [-o <file>.html]`:
 *  writes the report of a model from its benchmark result, its parity
 *  manifests in `test/zoo/<model>` and their tables in `.parity/results`.
 *  Without `-o` the page is `<model>.report.html` next to the result. */
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { parityFamilies, readBenchResult, reportHtml, writeReport } from './report.ts';

const SUFFIX = '.bench.json';
const pkg = resolve(fileURLToPath(new URL('../..', import.meta.url)));

/** `text` with no character that drives a terminal: a result file's own
 *  keys and strings are in the messages. */
const printable = (text: string) => text.replace(/[^\P{C}\n]/gu, '?');

try {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: { out: { type: 'string', short: 'o' } },
  });
  const [given] = positionals;
  if (positionals.length !== 1 || !given?.endsWith(SUFFIX)) {
    throw new Error(`usage: pnpm --filter runntime bench:report <model>${SUFFIX} [-o <file>.html]`);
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
  writeReport(out, reportHtml(result, families));
  console.log(`wrote ${out}`);
} catch (err) {
  console.error(printable(err instanceof Error ? err.message : String(err)));
  process.exit(1);
}
