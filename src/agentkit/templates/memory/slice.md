<!-- item -->
### ${id} [${location}] as_of=${as_of}
keywords: ${keywords}
summary: ${summary}
sources:
${sources}
body:
${body}

<!-- label -->
- ${slug} (scan=${scan}, count=${count}, checked=${checked}${streak}): ${label}

<!-- conflict -->
- (${first}, ${second}) status=${status} noted_at=${noted}

<!-- orphan -->
[synced partner deleted without redirect; verify local source, check against live channel cards, then resolve_conflict action=dismiss (or delete_item + resolve_conflict)]

<!-- partner_changed -->
[synced partner updated; read and verify both live sources, then update local and dismiss (or keep_b) if synced wins, or call record_conflict to refresh the open conflict if local still wins]

<!-- span -->
- telemetry_span_days=${telemetry_span_days}

<!-- short_span -->
- telemetry_span_days=${telemetry_span_days} (zero_read_items gated until >= 14d)

<!-- target -->
- target_channel=${slug} members=${count} soft_band=${minimum}..${maximum}

<!-- misses -->
- 14d_undelivered_read_misses=${count}

<!-- small -->
- small_channel_streak=${streak} (below drawer_soft_min=${minimum}; consider merging if >= 2)

<!-- large -->
- oversized_alert: ${count} > ${maximum} (prune obsolete/no_longer_useful/duplicates first, then split by co-usage if still oversized)

<!-- unread -->
- zero_read_items (${count}): ${items}

<!-- rediscovered -->
- recent_rediscovery_merges (${count}): ${items}

<!-- labels -->
## Channel labels

<!-- global_lines -->
## Global channel lines

<!-- conflicts -->
## Open conflicts

<!-- signals -->
## Maintenance signals

<!-- items -->
## Items on this page

<!-- source -->
  - ${value}
