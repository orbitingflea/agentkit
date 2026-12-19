"""Allow running `python -m agentkit.memory`."""

from __future__ import annotations

import sys

from agentkit.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["memory", *sys.argv[1:]]))
