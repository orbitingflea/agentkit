import sys

from agentkit.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["issue", *sys.argv[1:]]))
