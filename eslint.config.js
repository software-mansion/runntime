import js from '@eslint/js';
import tseslint from 'typescript-eslint';
import prettier from 'eslint-config-prettier';
import globals from 'globals';

/** Globals and properties React Native (Hermes) lacks: an entry has the
 *  global's `name`, or the `object` and `property`. `allowedIn` is the one
 *  file that may use it, behind a check that it exists. */
const restricted = [
  {
    name: 'Float16Array',
    message:
      'React Native (Hermes) has no Float16Array. Use f16ToF32 or f32ArrayToF16Bits, which work without it.',
    allowedIn: 'packages/runntime/src/core/weights/convert.ts',
  },
  {
    name: 'MessageChannel',
    message:
      'React Native (Hermes) has no MessageChannel. Check that it exists, as asyncCompile.ts does.',
    allowedIn: 'packages/runntime/src/core/gpu/asyncCompile.ts',
  },
  {
    object: 'Intl',
    property: 'Segmenter',
    message:
      'React Native (Hermes) has no Intl.Segmenter. Check that it exists, as chunks.ts does.',
    allowedIn: 'packages/runntime/src/zoo/versormt/chunks.ts',
  },
];

/** A block for `files` that restricts `entries`: globals with
 *  no-restricted-globals, properties with no-restricted-properties. */
function restrict(files, entries) {
  const globalNames = entries
    .filter((entry) => entry.name)
    .map(({ name, message }) => ({ name, message }));
  const properties = entries
    .filter((entry) => entry.property)
    .map(({ object, property, message }) => ({ object, property, message }));
  // 'off' for an empty list: a bare 'error' would keep an earlier block's list.
  return {
    files,
    rules: {
      'no-restricted-globals': globalNames.length > 0 ? ['error', ...globalNames] : 'off',
      'no-restricted-properties': properties.length > 0 ? ['error', ...properties] : 'off',
    },
  };
}

export default tseslint.config(
  {
    // `ignores` must be the only key here, otherwise it stops applying globally
    ignores: [
      '**/dist/**',
      '**/node_modules/**',
      '**/.astro/**',
      '**/.bench/**',
      '**/.venv/**',
      '.claude/**',
    ],
  },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    languageOptions: {
      globals: { ...globals.node, ...globals.browser },
    },
    rules: {
      '@typescript-eslint/no-unused-vars': [
        'warn',
        { argsIgnorePattern: '^_', varsIgnorePattern: '^_' },
      ],
      // only flag a destructuring pattern when every binding in it could be const
      'prefer-const': ['error', { destructuring: 'all' }],
    },
  },
  restrict(['packages/runntime/src/**'], restricted),
  // A later block replaces the rules, so each allowed file lists every entry but its own.
  ...restricted.map((allowed) =>
    restrict(
      [allowed.allowedIn],
      restricted.filter((other) => other !== allowed),
    ),
  ),
  prettier, // must be last — disables formatting rules
);
