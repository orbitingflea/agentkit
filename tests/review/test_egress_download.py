"""End-to-end download framing through the Unix-socket proxy."""

import http.client
import io
import socket
import tempfile
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from agentkit.review._egress import PrivacyProxyServer


@pytest.mark.parametrize("chunked", [False, True])
def test_conditional_range_download(
    monkeypatch: pytest.MonkeyPatch, chunked: bool
) -> None:
    data = b"x" * (256 * 1024)
    if chunked:
        wire = b"Transfer-Encoding: chunked\r\n\r\n40000\r\n" + data + b"\r\n0\r\n\r\n"
    else:
        wire = b"Content-Length: 262144\r\n\r\n" + data
    upstream = Mock()
    upstream.makefile.return_value = io.BytesIO(
        b"HTTP/1.1 206 Partial Content\r\n" + wire
    )
    response = http.client.HTTPResponse(upstream)
    response.begin()
    redirect = Mock(status=302, reason="Found")
    redirect.getheaders.return_value = [
        ("Location", "https://account.blob.core.windows.net/file")
    ]
    redirect.read.return_value = b""
    connection = Mock()
    connection.getresponse.side_effect = [redirect, response]
    monkeypatch.setattr(http.client, "HTTPSConnection", Mock(return_value=connection))
    reads = Mock(wraps=response.read)
    monkeypatch.setattr(response, "read", reads)
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        path = Path(folder) / "proxy.sock"
        with (
            PrivacyProxyServer(
                path,
                host_config=Path(folder) / "missing.toml",
                extra_allowed_hosts=["api.github.com"],
            ) as proxy,
            socket.socket(socket.AF_UNIX) as client,
        ):
            client.settimeout(5)
            client.connect(str(path))
            client.sendall(
                b'GET /download HTTP/1.1\r\nHost: api.github.com\r\nRange: bytes=1-\r\nIf-Range: "version"\r\n\r\n'
            )
            proxy.handle_request()
            with http.client.HTTPResponse(client) as result:
                result.begin()
                assert result.status == 206
                assert result.read() == data
    assert len(reads.call_args_list) > 1
    assert all(
        call.args and 0 < call.args[0] < len(data) for call in reads.call_args_list
    )
    assert connection.putheader.call_args_list.count(call("If-Range", '"version"')) == 2
