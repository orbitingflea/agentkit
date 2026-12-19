---
name: ${name}
description: Allowlist-restricted agent
${tools}
mainAgent: true
subagent: false
---
Follow the user prompt using only the tools provided in this session.

<!-- readonly -->
tools:
  - read_file

<!-- empty -->
tools: []
