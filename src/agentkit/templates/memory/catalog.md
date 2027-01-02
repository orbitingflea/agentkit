<!-- replay -->
[agentkit-memory] Replayed memory notes after compaction (session `${session}`; read others via `${command}`):

<!-- snapshot -->
  * ${id} [${date}; ${tag}]: ${line} (sources: ${sources})

<!-- conflict -->
- [CONFLICT — verify both sources via `agentkit memory source show <id>` before acting]

<!-- current -->
    (current live ${line}) (sources: ${sources})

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
