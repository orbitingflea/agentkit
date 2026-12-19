"""Allow `python3 -m agentkit.review`."""

import sys

from agentkit.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["review", *sys.argv[1:]]))
