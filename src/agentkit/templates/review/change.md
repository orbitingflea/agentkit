<!-- bullet -->
- ${value}

<!-- truncated -->
(Showing first ${shown} of ${total} ${noun}.)

<!-- change -->
## The change

<!-- git -->
Your tools are read-only; inspect code statically and do not run tests. `${code}` is a git repository. `HEAD` holds the base before the change, and the change is staged in the index. Use the read-only git diff tool to inspect the staged diff against `HEAD`. Write any file location as `<path>:<line>` relative to `${code}`.

<!-- commits -->
### Commits, oldest first

<!-- full -->
Full untruncated commit subjects are at `${path}`.

<!-- changed -->
### Changed files

<!-- directory -->
Your tools are read-only; inspect code statically and do not run tests. `${code}` holds a frozen read-only copy of the files under review. Write any file location as `<path>:<line>` relative to `${code}`.

<!-- files -->
### Files

<!-- inspected -->
### Inspected attachments

<!-- inspect_note -->
Check these paths against Rules alongside `${code}`. Write locations in them as `${root}/...:<line>`.

<!-- reference -->
### Reference attachments

<!-- reference_note -->
Context only. Do not check these paths against Rules unless Rules ask to check them.

<!-- attachment -->
- ${filename}: ${path}

<!-- rules -->
## Rules

${text}

<!-- repository -->
### Target repository

- Repository: `${slug}`
- Name: `${name}`

<!-- choice -->
- `${name}`: ${meaning}

<!-- choices -->
## Allowed choices

${entries}

## Reply format (JSON only)

Return one JSON object: {"choice": "<name>", "reason": "..."}

<!-- abstain -->
You may give `${verdict}` when you cannot judge a finding. That ballot is not ranked.
