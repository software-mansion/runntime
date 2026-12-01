/** ruNNtime against raw ONNX Runtime Web, tensor in to tensor out. Kept out
 *  of `vitest.config.ts` so `pnpm test` never runs it. Model files come from
 *  `bench/ort/download.sh`, in RUNNTIME_ORT_BENCH_DIR
 *  (~/.cache/runntime-ort-bench by default). */
import { execSync } from 'node:child_process';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { playwright } from '@vitest/browser-playwright';
import typegpu from 'unplugin-typegpu/vite';
import { defineConfig } from 'vitest/config';

const at = (path: string) => fileURLToPath(new URL(path, import.meta.url));
const modelsDir = process.env.RUNNTIME_ORT_BENCH_DIR ?? `${homedir()}/.cache/runntime-ort-bench`;
const gitHead = (() => {
  try {
    return execSync('git rev-parse --short HEAD', { encoding: 'utf8' }).trim();
  } catch {
    return 'unknown';
  }
})();
/** ORT_BENCH_PROFILE=stock launches Chromium with no extra flags, as users
 *  run it. The default, flagged, adds the two WebGPU flags the GPU tests use:
 *  they expose experimental features (chromium-experimental-subgroup-matrix)
 *  and full-resolution timestamp queries. Each profile saves its own results. */
const profile = process.env.ORT_BENCH_PROFILE ?? 'flagged';
if (profile !== 'stock' && profile !== 'flagged') {
  throw new Error(`ORT_BENCH_PROFILE must be stock or flagged, got ${profile}`);
}
const browserArgs =
  profile === 'stock' ? [] : ['--enable-unsafe-webgpu', '--enable-webgpu-developer-features'];
const resultsDir = at(profile === 'stock' ? '../../.bench/ort-stock' : '../../.bench/ort');
const ortDist = fileURLToPath(new URL('../../node_modules/onnxruntime-web/dist/', import.meta.url));

export default defineConfig({
  root: at('../..'),
  plugins: [typegpu()],
  optimizeDeps: { include: ['typegpu', '@huggingface/tokenizers'], exclude: ['onnxruntime-web'] },
  server: {
    fs: { allow: [at('../../../..'), modelsDir, ortDist] },
    // Cross-origin isolation, so ORT's wasm side can use threads for any op
    // it keeps on the CPU.
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  test: {
    name: 'ort-bench',
    include: [`bench/ort/${process.env.ORT_BENCH_CASE ?? '*'}.ort.ts`],
    provide: {
      ortModelsDir: modelsDir,
      ortDist,
      ortResultsDir: resultsDir,
      benchProfile: profile,
      benchArgs: browserArgs.join(' '),
      gitHead,
      benchEps: process.env.ORT_BENCH_EPS ?? 'native,jsep',
      benchRounds: Number(process.env.ORT_BENCH_ROUNDS ?? 6),
      benchRoundMs: Number(process.env.ORT_BENCH_ROUND_MS ?? 1500),
      benchOnly: process.env.ORT_BENCH_ONLY ?? '',
      minilmShapes: process.env.MINILM_SHAPES ?? '1x128,32x128',
      minilmReal: process.env.MINILM_REAL ?? '',
    },
    // One file at a time: two pages sharing the GPU would time each other.
    fileParallelism: false,
    // ORT throws some graph-capture failures from inside its own async
    // callbacks; runCase records the row as failed instead.
    dangerouslyIgnoreUnhandledErrors: true,
    testTimeout: 1_800_000,
    hookTimeout: 600_000,
    browser: {
      enabled: true,
      headless: true,
      provider: playwright({
        launchOptions: {
          channel: 'chromium',
          args: browserArgs,
        },
      }),
      instances: [{ browser: 'chromium' }],
    },
  },
});
