import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    environment: 'node',
    setupFiles: ['./vitest.setup.ts'],
    globals: true,
    // The TypeScript/Vitest suite lives in ./test. The ./tests directory
    // contains node:test (.test.mjs) suites executed via `node --test`
    // (see tools/verify.mjs); letting Vitest collect them produces
    // "No test suite found" failures.
    include: [
      'test/**/*.{test,spec}.{ts,tsx}',
      'tests/**/*.{test,spec}.{ts,tsx}'
    ],
  },
});
