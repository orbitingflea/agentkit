<!-- section -->
[plugin:${name}]
${text}

<!-- preamble -->
Multiple plugins share this session. Follow each [plugin:<name>] section above. When a turn requests one plugin, reply directly in that plugin's required format. When a turn requests multiple plugins, reply with ONE JSON object mapping each requested plugin name to its output, e.g. ${example}.

<!-- single -->
[plugin:${name}]
${text}

Answer only [plugin:${name}] in its required format.

<!-- reply -->
Reply with one JSON object containing keys: ${keys}.
