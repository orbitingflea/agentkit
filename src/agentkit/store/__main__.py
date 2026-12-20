import sys

from agentkit.cli import main

raise SystemExit(main(["store", *sys.argv[1:]]))
