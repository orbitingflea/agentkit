<!-- triage -->
Wake: L0 buffer triage (${reason}) — map buffered items to target channels (`channel_assignments`), or return direct `operations`

<!-- buffer -->
- buffered_batch_count=${count}

<!-- absorb -->
Wake: L0 buffer absorption into `${channel}` (${count} buffered card(s); ${reason})

<!-- patrol -->
Wake: ${kind} on channel `${channel}` (${reason})

<!-- blocked -->
- ${id}: [blocked: H5 synced compactor cannot inspect local items]

<!-- unverified -->
- ${id}: [unverified: ${error}]

<!-- verified -->
- ${id} (${ref}) [verified, receipt issued]:
${excerpt}

<!-- unchecked -->
- ${id} (${ref}) [unverified: ${reason}]

<!-- gate -->
${error}. Request `verify_sources` for both sides, or keep both unmodified in `conflicts.json` (Path A) if a source is unverifiable.
