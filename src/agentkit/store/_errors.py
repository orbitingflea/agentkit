"""Typed exceptions for the centralized artifact and transcript store."""

from __future__ import annotations


class StoreError(Exception):
    """Base error raised by store storage, server, or client operations."""


class StoreConfigError(StoreError):
    """Raised when store configuration or parameters are invalid."""


class StoreAuthError(StoreError):
    """Raised when authentication credentials are missing, invalid, or revoked."""


class StoreForbiddenError(StoreError):
    """Raised when an authenticated caller lacks permission for an operation."""


class StoreNotFoundError(StoreError):
    """Raised when a requested artifact, alias, or session cannot be found."""


class StoreConflictError(StoreError):
    """Raised on ownership conflicts, duplicate active tokens, or alias collisions."""


class StoreLimitError(StoreError):
    """Raised when an upload or payload exceeds configured size limits."""
