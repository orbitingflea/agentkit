<!-- initial -->
Write a compact sidebar label for this chat thread, matching the conversation's main language.
Rules:
- Output ONLY the title on a single line (no quotes, no markdown, no emoji prefix, no explanation).
- Keep it ultra-brief: 2 to 4 words, or 4 to 8 Chinese characters, max ${max_title_chars} half-width units (each Chinese or full-width character counts as 2).
- Name only the core topic; drop filler verbs and extra details.
- If the current title is already a clear, accurate short label, output UNCHANGED.

Current title: ${current_title}

Conversation:
${transcript}


<!-- refine -->
Review the current title of this chat thread against the conversation and update it only if the topic has clearly shifted or clarified.
Rules:
- Match the conversation's main language.
- If the current title still summarizes the thread well, output UNCHANGED.
- Otherwise output ONLY the new compact sidebar label on a single line (no quotes, no markdown, no emoji prefix, no explanation).
- Keep it ultra-brief: 2 to 4 words, or 4 to 8 Chinese characters, max ${max_title_chars} half-width units (each Chinese or full-width character counts as 2).
- Name only the core topic; drop filler verbs and extra details.

Current title: ${current_title}

Conversation:
${transcript}
