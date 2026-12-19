import { defineConfig } from "vitest/config";

// In a forked worker the runner's parent is vitest, so launch detection never walks up to the
// agent or T3 server that started the test run.
export default defineConfig({ test: { pool: "forks", setupFiles: ["./vitest.setup.ts"] } });
