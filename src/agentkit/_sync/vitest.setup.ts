// The tests run inside agents that T3 Code or agentkit starts; the hooks under test must not see how.
for (const name of Object.keys(process.env)) {
  if (
    /^T3(CODE)?_/.test(name) ||
    name === "CODEX_INTERNAL_ORIGINATOR_OVERRIDE" ||
    name === "AGENTKIT_AUTOMATED"
  ) {
    delete process.env[name];
  }
}
