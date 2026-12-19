<!-- header -->
# v2-to-v3 Dry-Run Rebuild Report (Human Checkpoint 2)

- Generated at: `${generated_at}`
- Ready for cutover: `${ready}`
- Refs rewritten: `${rewritten}`
- In-flight batch: `${in_flight}`
- Lint issues: `${lint}`
- Missing dispositions: `${missing}`
- Unresolved dispositions: `${unresolved}`
- Ref overflow items: `${overflow}`

## Counts & Dispositions
- Legacy items: total=${legacy_total} (synced=${legacy_synced}, local=${legacy_local})
- v3 items: total=${total} (synced=${synced}, local=${local}, buffer=${buffer})
- Dispositions: `${dispositions}`
- Sources: anchored=${anchored}, legacy=${legacy}, verified_as_of=${verified}

## Body Length Quantiles (chars)
- Before (v2): ${before}
- After (v3): ${after}

## Channels

<!-- lengths -->
count=${count}, min=${min}, p10=${p10}, p50=${p50}, p90=${p90}, p95=${p95}, max=${max}

<!-- channel -->
- `${slug}` (${scan}): total=${total} (synced=${synced}, local=${local}) [${status}]

<!-- samples -->
## Random Side-by-Side Sample (${size} items, seed=${seed})

<!-- sample -->
### ${index}. `${legacy_id}` (${pool}, ${length} chars) -> `${action}`
- Old summary: ${summary}
- Old excerpt: ${excerpt}

<!-- dropped -->
- Drop reason: ${reason}

<!-- item -->
- New `${id}` (${body_len} chars, channels=[${channels}], as_of=${as_of}): ${summary}
