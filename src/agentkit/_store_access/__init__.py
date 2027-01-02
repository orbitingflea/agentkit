"""Token services of the artifact store, shared by modules."""

import typing as _typing
from importlib import import_module as _import_module

if _typing.TYPE_CHECKING:
    from agentkit._store_access import _client as _client
    from agentkit._store_access import _core as _core
    from agentkit._store_access import _delta as _delta
    from agentkit._store_access import _http as _http
    from agentkit._store_access import _sessions as _sessions
    from agentkit._store_access import _tokens as _tokens
    from agentkit._store_access import _transcript as _transcript
    from agentkit._store_access import _types as _types
    from agentkit._store_access._client import StoreClient, resolve_client_config
    from agentkit._store_access._http import TokenHTTPServer, TokenRequestHandler
    from agentkit._store_access._tokens import validate_client_url
    from agentkit._store_access._types import (
        StoreError,
        StoreHttpError,
        StoreValidationError,
    )

_SUBMODULES: frozenset[str] = frozenset(
    {
        "_client",
        "_core",
        "_delta",
        "_http",
        "_sessions",
        "_tokens",
        "_transcript",
        "_types",
    }
)

_EXPORTS: dict[str, str] = {
    name: module
    for module, names in (
        ("._client", ("StoreClient", "resolve_client_config")),
        ("._http", ("TokenHTTPServer", "TokenRequestHandler")),
        ("._tokens", ("validate_client_url",)),
        (
            "._types",
            ("StoreError", "StoreHttpError", "StoreValidationError"),
        ),
    )
    for name in names
}

__all__ = [
    "StoreClient",
    "StoreError",
    "StoreHttpError",
    "StoreValidationError",
    "TokenHTTPServer",
    "TokenRequestHandler",
    "resolve_client_config",
    "validate_client_url",
]


if not _typing.TYPE_CHECKING:

    def __getattr__(name: str) -> _typing.Any:
        if name in _SUBMODULES:
            value = _import_module(f".{name}", __name__)
            globals()[name] = value
            return value
        module_name = _EXPORTS.get(name)
        if module_name is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = getattr(_import_module(module_name, __name__), name)
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted({*globals(), *__all__, *_SUBMODULES})
