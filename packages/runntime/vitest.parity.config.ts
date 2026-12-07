/** The parity project: zoo models against saved outputs of their PyTorch
 *  references, on the real GPU. Kept out of `vitest.config.ts` so `pnpm test`
 *  never runs it. */
import { homedir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { playwright } from '@vitest/browser-playwright';
import typegpu from 'unplugin-typegpu/vite';
import { defineConfig } from 'vitest/config';

const at = (path: string) => fileURLToPath(new URL(path, import.meta.url));

/** Where the references are: one folder per model family, written by
 *  `tools/parity`. */
const REFERENCES = process.env.RUNNTIME_PARITY_DIR ?? join(homedir(), '.cache', 'runntime-parity');

/** A folder with the `modelPath` files, each at the path of its URL. When
 *  set, the tests read them from it and not from the network. */
const WEIGHTS = process.env.RUNNTIME_PARITY_WEIGHTS_DIR
  ? resolve(process.env.RUNNTIME_PARITY_WEIGHTS_DIR)
  : '';

export default defineConfig({
  plugins: [typegpu()],
  optimizeDeps: { include: ['typegpu'] },
  // The page reads the references and the local weights over the dev server.
  server: { fs: { allow: [at('../..'), REFERENCES, ...(WEIGHTS ? [WEIGHTS] : [])] } },
  test: {
    name: 'parity',
    include: ['test/**/*.parity.ts'],
    provide: {
      parityDir: REFERENCES,
      parityWeightsDir: WEIGHTS,
      parityResultsDir: at('.parity/results'),
    },
    // One file at a time: each loads whole models onto the one GPU.
    fileParallelism: false,
    testTimeout: 300_000,
    // A hook downloads a whole model, gigabytes for the largest.
    hookTimeout: 1_800_000,
    browser: {
      enabled: true,
      headless: true,
      provider: playwright({
        launchOptions: { channel: 'chromium', args: ['--enable-unsafe-webgpu'] },
      }),
      instances: [{ browser: 'chromium' }],
    },
  },
});
