"""Module entrypoint for `python -m agentkit.chat`."""

import sys

from agentkit.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["chat", *sys.argv[1:]]))
