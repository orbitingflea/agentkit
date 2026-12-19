Judge each deduplicated finding against the instructions under Rules.

${change}

${rules}

## Findings
${findings}

## Reply format (JSON only)

Allowed verdicts, ordered mildest to strictest: ${allowed}.${abstain}${meanings}
Every ballot must include a non-empty `reason` that explains the verdict.
Return one JSON object giving one ballot for every finding id:
{"votes": [{"id": "I01", "verdict": "...", "reason": "..."}]}
