<!-- replay -->
[agentkit-memory] Replayed catalog after compaction (session `${session}`; read via `${command}`):

<!-- overflow -->
[agentkit-memory] Overflow batch ${token} (session `${session}`; read via `${command}`):

<!-- snapshot -->
  * ${id} [${date}; ${tag}]: ${line} (sources: ${sources})

<!-- conflict -->
- [CONFLICT — verify both sources via `agentkit memory source show <id>` before acting]

<!-- current -->
    (current live ${id} [${date}]: ${summary})

<!-- unavailable -->
  * ${id} [unavailable — verify via `agentkit memory source show ${id}`]

<!-- channel -->
# ${slug} (${scan}, ${count} items): ${label}

<!-- channel_listing -->
- ${slug} (${scan}, ${count}): ${label}

<!-- verification -->
conflict: partner=${partner}${extra} status=${status} (verify both via `agentkit memory source show <id>`)

<!-- issue -->
- ${file}: ${message}

<!-- nested -->
  * ${line} (sources: ${sources})
