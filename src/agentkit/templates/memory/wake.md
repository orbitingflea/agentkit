<!-- flush -->
Wake: L0 buffer flush (${reason}) — inspect target channels with `read_channel`, verify conflicts with `verify_source`, and commit changes with `apply_operations`

<!-- buffer -->
- buffered_batch_count=${count}

<!-- patrol -->
Wake: ${kind} on channel `${channel}` (${reason})

<!-- blocked -->
- ${id}: [blocked: H5 synced compactor cannot inspect local items]

<!-- unverified -->
- ${id}: [unverified: ${error}]

<!-- not_in_store -->
- ${id}: [source_not_in_store: delete this card unless an open conflict names it]

<!-- redirected -->
- ${id}: [redirected to ${targets}]

<!-- verified -->
- ${id} (${ref}) [verified, receipt issued]:
${excerpt}

<!-- unchecked -->
- ${id} (${ref}) [unverified: ${reason}]

<!-- gate -->
${error}. Call `verify_source` for both sides, or keep both unmodified in `conflicts.json` (Path A) if a source is unverifiable.
