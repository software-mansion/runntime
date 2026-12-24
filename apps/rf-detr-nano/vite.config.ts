import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';

const here = (p: string) => fileURLToPath(new URL(p, import.meta.url));

export default defineConfig({
  // One copy of typegpu for the app and the linked runntime package.
  resolve: { dedupe: ['typegpu'] },
  optimizeDeps: { exclude: ['runntime'] },
  build: {
    target: 'es2022',
    rollupOptions: {
      input: {
        index: here('./index.html'),
        bench: here('./bench.html'),
        check: here('./check.html'),
      },
    },
  },
});
