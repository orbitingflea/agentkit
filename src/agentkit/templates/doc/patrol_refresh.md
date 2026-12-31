Refresh only `${target_folder}` in `${repo_name}` (`${repo_path}`) using `agentkit-doc` (OKF v0.2); do not touch other folders.

${context}

Current-state pages keep only verified sourced claims that add information beyond current code and never contradict it; before deleting unsourced claims, look up their source with `agentkit memory` or `agentkit view <id>`, never by scanning raw archives, and reconcile overlapping facts with `agentkit memory` if enabled. Historical `Record` pages stay intact except for factual errors or deprecation. Finish by passing `${check_cmd}`, committing explicit paths, and running `${mark_visited_cmd}`.
