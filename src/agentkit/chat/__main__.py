"""Module entrypoint for `python -m agentkit-chat`."""

from agentkit.chat._cli import entrypoint

if __name__ == "__main__":
    raise SystemExit(entrypoint())
