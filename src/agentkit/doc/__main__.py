"""Allow running python -m agentkit.doc."""

from __future__ import annotations

import sys

from agentkit.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["doc", *sys.argv[1:]]))
