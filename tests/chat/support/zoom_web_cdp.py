"""Shared local fake Chrome DevTools Protocol server for Zoom Web tests."""

from __future__ import annotations

import http.server
import json
import socket
import threading
from collections.abc import Callable
from typing import Any, Self

from websockets.sync.server import ServerConnection, serve


class FakeCdpServer:
    """Minimal loopback HTTP + WebSocket CDP server for tests."""

    def __init__(
        self,
        *,
        targets: list[dict[str, Any]] | None = None,
        page_url: str = "https://app.zoom.us/wc/1234567890/join",
        on_evaluate: Callable[[str], Any] | None = None,
    ) -> None:
        self.targets = targets
        self.page_url = page_url
        self.on_evaluate = on_evaluate
        self.inserted: list[str] = []
        self.keys: list[dict[str, Any]] = []
        self._ws_server: Any = None
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._threads: list[threading.Thread] = []
        self.http_port = 0
        self.ws_url = ""

    @property
    def cdp_url(self) -> str:
        return f"http://127.0.0.1:{self.http_port}"

    def _ws_handler(self, ws: ServerConnection) -> None:
        for raw in ws:
            msg = json.loads(raw)
            cid, method, params = msg["id"], msg["method"], msg.get("params", {})
            if method == "Runtime.evaluate":
                expr = str(params.get("expression", ""))
                val = self.on_evaluate(expr) if self.on_evaluate is not None else expr
                ws.send(json.dumps({"id": cid, "result": {"result": {"value": val}}}))
            elif method == "Input.insertText":
                self.inserted.append(str(params["text"]))
                ws.send(json.dumps({"id": cid, "result": {}}))
            elif method == "Input.dispatchKeyEvent":
                self.keys.append(dict(params))
                ws.send(json.dumps({"id": cid, "result": {}}))

    def __enter__(self) -> Self:
        self._ws_server = serve(self._ws_handler, "127.0.0.1", 0)
        assert isinstance(self._ws_server.socket, socket.socket)
        ws_url = (
            f"ws://127.0.0.1:{self._ws_server.socket.getsockname()[1]}/devtools/page/1"
        )
        self.ws_url = ws_url
        server_ref = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                payload = server_ref.targets
                if payload is None:
                    payload = [
                        {
                            "type": "page",
                            "url": "https://example.com/",
                            "webSocketDebuggerUrl": "ws://127.0.0.1:1/x",
                        },
                        {
                            "type": "page",
                            "url": server_ref.page_url,
                            "webSocketDebuggerUrl": ws_url,
                        },
                    ]
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                _ = (format, args)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http_port = self._httpd.server_address[1]
        for fn in (self._ws_server.serve_forever, self._httpd.serve_forever):
            t = threading.Thread(target=fn, daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def __exit__(self, *_: object) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._ws_server is not None:
            self._ws_server.shutdown()
        for t in self._threads:
            t.join(timeout=3.0)
