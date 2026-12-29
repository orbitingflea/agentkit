<!-- description -->
Review a GitHub pull request (`agentkit review pr <url>`) or run offline code review / classification on a frozen read-only input. Exit codes: 0 complete, 3 partial failure, 1 workflow failure, 2 bad input, config error, or refusal.

<!-- issue_hint -->
After the pull request is merged, file the findings that remain by running: agentkit review file-issues $run_id FINDING_ID...$host
