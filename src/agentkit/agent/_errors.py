# Exception hierarchy shared by every agentkit module.

from __future__ import annotations


class AgentKitAgentError(Exception):
    """Base error raised for invalid configuration or ledger failures."""


class ConfigError(AgentKitAgentError):
    """Raised when call metadata, timestamps, or query arguments are invalid."""


class LedgerError(AgentKitAgentError):
    """Raised when opening, reading, writing, or pruning the SQLite ledger fails."""


class SessionViewError(AgentKitAgentError):
    """Raised when reading, decoding, or forwarding a session view fails."""


class _T3UnavailableError(SessionViewError):
    """Internal marker for T3 start/non-zero failures eligible for archive fallback."""


class _MissingFileError(SessionViewError):
    """Internal marker for an absent transcript file eligible for archive fallback."""


class SubscriptionError(AgentKitAgentError):
    """Raised when reading or updating session subscription state fails."""
