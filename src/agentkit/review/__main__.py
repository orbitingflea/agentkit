"""Allow `python3 -m agentkit.review`."""

from agentkit.review._cli import entrypoint

if __name__ == "__main__":
    raise SystemExit(entrypoint())
