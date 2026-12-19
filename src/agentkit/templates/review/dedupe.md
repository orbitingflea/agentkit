Several reviewers checked the change below. Group duplicate findings so each issue is judged once.

${change}

## Findings
${findings}

## Reply format (JSON only)

Return a single JSON object with key `duplicates` (empty list if none). Use each id at most once. Only merge findings reporting the same problem:
{"duplicates": [{"keep": "I01", "drop": ["I02"]}]}
