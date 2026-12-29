"""Unix stream sockets on POSIX and on Windows, where Python itself offers none.

The push gate copies this file next to its hook helper, so it imports only the
standard library.
"""

from __future__ import annotations

import os
import socket
import stat
import sys

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _AF_UNIX = 1
    _INVALID_SOCKET = ctypes.c_size_t(-1).value
    _WSA_FLAG_OVERLAPPED = 0x01
    _WSA_FLAG_NO_HANDLE_INHERIT = 0x80
    _PATH_BYTES = 108
    _IO_REPARSE_TAG_AF_UNIX = 0x80000023

    class _SockaddrUn(ctypes.Structure):
        _fields_ = (
            ("sun_family", ctypes.c_ushort),
            ("sun_path", ctypes.c_char * _PATH_BYTES),
        )

    _ws2 = ctypes.WinDLL("ws2_32", use_last_error=True)
    _ws2.WSASocketW.restype = ctypes.c_size_t
    _ws2.WSASocketW.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.UINT,
        wintypes.DWORD,
    )
    for _name in ("bind", "connect"):
        getattr(_ws2, _name).argtypes = (
            ctypes.c_size_t,
            ctypes.POINTER(_SockaddrUn),
            ctypes.c_int,
        )
    _ws2.accept.restype = ctypes.c_size_t
    _ws2.accept.argtypes = (ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p)

    def _wrap(handle: int) -> socket.socket:
        if handle == _INVALID_SOCKET:
            raise ctypes.WinError(ctypes.get_last_error())
        return socket.socket(_AF_UNIX, socket.SOCK_STREAM, 0, fileno=handle)

    def _open(call: str, path: str) -> socket.socket:
        raw = path.encode("utf-8")
        if len(raw) >= _PATH_BYTES:
            raise OSError(f"Unix socket path is too long: {path}")
        # Importing socket has already started Winsock.
        flags = _WSA_FLAG_OVERLAPPED | _WSA_FLAG_NO_HANDLE_INHERIT
        sock = _wrap(_ws2.WSASocketW(_AF_UNIX, socket.SOCK_STREAM, 0, None, 0, flags))
        address = _SockaddrUn(_AF_UNIX, raw)
        size = ctypes.sizeof(address)
        if getattr(_ws2, call)(sock.fileno(), ctypes.byref(address), size) != 0:
            error = ctypes.WinError(ctypes.get_last_error())
            sock.close()
            raise error
        return sock

    def bind_unix(path: str) -> socket.socket:
        """Return a socket bound to ``path``, which must not exist yet."""
        return _open("bind", path)

    def connect_unix(path: str, timeout: float | None = None) -> socket.socket:
        """Return a socket connected to the listener at ``path``."""
        # Windows refuses at once where POSIX waits for a busy listener.
        sock = _open("connect", path)
        sock.settimeout(timeout)
        return sock

    def accept_unix(listener: socket.socket) -> socket.socket:
        """Wait for the next connection to ``listener``."""
        conn = _wrap(_ws2.accept(listener.fileno(), None, None))
        os.set_handle_inheritable(conn.fileno(), False)
        return conn

    def is_unix_socket(path: str) -> bool:
        """Tell whether ``path`` itself is a socket; raise OSError when it is absent."""
        return os.lstat(path).st_reparse_tag == _IO_REPARSE_TAG_AF_UNIX

else:

    def bind_unix(path: str) -> socket.socket:
        """Return a socket bound to ``path``, which must not exist yet."""
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(path)
            os.chmod(path, 0o600)
        except OSError:
            sock.close()
            raise
        return sock

    def connect_unix(path: str, timeout: float | None = None) -> socket.socket:
        """Return a socket connected to the listener at ``path``."""
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(path)
        except OSError:
            sock.close()
            raise
        return sock

    def accept_unix(listener: socket.socket) -> socket.socket:
        """Wait for the next connection to ``listener``."""
        return listener.accept()[0]

    def is_unix_socket(path: str) -> bool:
        """Tell whether ``path`` itself is a socket; raise OSError when it is absent."""
        return stat.S_ISSOCK(os.lstat(path).st_mode)
