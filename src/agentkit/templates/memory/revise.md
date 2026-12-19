${organizer} Role: Extractor soft write-lint review.

${constitution}

Return a JSON array for the flagged drafts below only. Choose one action per draft:
1. Split or revise it into clean atomic card(s) (preserving valid `evidence`).
2. Drop it by omitting it from the array if nothing worth keeping remains or it is a duplicate.
3. Keep it as-is by returning the draft with `"force": true` and a concise `"force_reason": "..."` explaining why the warning is wrong under the constitution.

Flagged drafts:
