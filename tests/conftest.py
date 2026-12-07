"""Pytest fixtures providing a local multithreaded HTTP server for deterministic tests."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator

import pytest


@dataclass
class LocalServerHandle:
    """Handle to a running local ThreadingHTTPServer instance."""

    server: ThreadingHTTPServer
    base_url: str
    requested_paths: list[str] = field(default_factory=list)
    flaky_attempts: dict[str, int] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record_path(self, path: str) -> None:
        with self._lock:
            self.requested_paths.append(path)

    def next_flaky_attempt(self, key: str) -> int:
        with self._lock:
            attempt = self.flaky_attempts.get(key, 0) + 1
            self.flaky_attempts[key] = attempt
            return attempt

    def next_counter(self, key: str) -> int:
        with self._lock:
            val = self.counters.get(key, 0) + 1
            self.counters[key] = val
            return val

    def reset_flaky(self) -> None:
        with self._lock:
            self.flaky_attempts.clear()

    def clear_history(self) -> None:
        with self._lock:
            self.requested_paths.clear()


def _make_handler(handle: LocalServerHandle) -> type[BaseHTTPRequestHandler]:
    class TestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            # Silence standard HTTP server stderr logging during pytest runs.
            return

        def _send_bytes(
            self,
            status: int,
            body: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                if extra_headers:
                    for key, val in extra_headers.items():
                        self.send_header(key, val)
                self.end_headers()
                if body:
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass

        def do_GET(self) -> None:  # noqa: N802
            handle.record_path(self.path)

            if self.path == "/robots.txt":
                body = b"User-agent: *\nDisallow: /blocked\n"
                self._send_bytes(200, body, "text/plain; charset=utf-8")
                return

            if self.path.startswith("/fast/"):
                slug = self.path.split("/")[-1]
                html = (
                    f"<!doctype html><html><head><title>Fast Page {slug}</title></head>"
                    f"<body><h1>Fast {slug}</h1>"
                    f"<a href='/a'>A</a><a href='/b'>B</a></body></html>"
                ).encode("utf-8")
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path.startswith("/slow/"):
                slug = self.path.split("/")[-1]
                time.sleep(0.25)
                html = (
                    f"<!doctype html><html><head><title>Slow Page {slug}</title></head>"
                    f"<body><h1>Slow {slug}</h1>"
                    f"<a href='/1'>1</a><a href='/2'>2</a><a href='/3'>3</a></body></html>"
                ).encode("utf-8")
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/very-slow":
                time.sleep(1.2)
                html = b"<html><head><title>Too Slow</title></head><body></body></html>"
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/no-title":
                html = (
                    b"<html><body><a name='anchor'>Anchor</a>"
                    b"<a href='https://example.com'>Link</a></body></html>"
                )
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/whitespace-title":
                html = (
                    b"<html><head><title>\n  Multi   Line\tTitle \n</title></head>"
                    b"<body><a href='/x'>X</a></body></html>"
                )
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/json":
                self._send_bytes(200, b'{"status": "ok"}', "application/json")
                return

            if self.path == "/blocked":
                html = b"<html><head><title>Secret</title></head><body>Blocked</body></html>"
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path.startswith("/flaky/"):
                attempt = handle.next_flaky_attempt(self.path)
                if attempt == 1:
                    self._send_bytes(503, b"Service Unavailable", "text/plain")
                    return
                html = (
                    b"<html><head><title>Recovered Page</title></head>"
                    b"<body><a href='/ok'>OK</a></body></html>"
                )
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/missing":
                self._send_bytes(404, b"<html><body>Not Found</body></html>", "text/html")
                return

            # --- Phase 6 routes ---
            if self.path == "/static":
                html = (
                    "<!doctype html><html lang='en'><head>"
                    "<title>Static Article</title>"
                    "<meta name='description' content='Full static HTML content'>"
                    "<link rel='canonical' href='/static'>"
                    "</head><body>"
                    "<h1>Main Heading</h1><h2>Sub Heading</h2><h3>Minor Heading</h3>"
                    "<p>" + ("Parallel web crawling extracts structured content from HTML. " * 6) + "</p>"
                    "<a href='/site/a'>Internal Link</a>"
                    "<a href='https://external.example.com/ref'>External Link</a>"
                    "<img src='/img/logo.png' alt='Site Logo'>"
                    "<script>var unused = 1;</script><style>body{margin:0}</style>"
                    "</body></html>"
                ).encode("utf-8")
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/js-app":
                html = (
                    b"<!doctype html><html><head><title>JS App</title></head>"
                    b"<body><div id='root'></div>"
                    b"<noscript>Please enable JavaScript to view this app.</noscript>"
                    b"<script>document.getElementById('root').innerText = "
                    b"'Rendered dynamic content injected by JavaScript for testing.';</script>"
                    b"</body></html>"
                )
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/next-data":
                payload = json.dumps(
                    {
                        "props": {
                            "pageProps": {
                                "headline": "Embedded Next.js Article",
                                "summary": "Hydrated state extracted directly without a browser.",
                            }
                        }
                    }
                )
                html = (
                    "<!doctype html><html><head><title>Next Data Page</title></head>"
                    f"<body><div id='__next'></div>"
                    f"<script id='__NEXT_DATA__' type='application/json'>{payload}</script>"
                    "</body></html>"
                ).encode("utf-8")
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/changing":
                seq_num = handle.next_counter("changing")
                html = (
                    f"<!doctype html><html><head><title>Changing Feed</title></head>"
                    f"<body><h1>Live Update</h1>"
                    f"<p>Breaking bulletin revision number {seq_num} published now.</p>"
                    f"</body></html>"
                ).encode("utf-8")
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/volatile":
                seq_num = handle.next_counter("volatile")
                html = (
                    "<!doctype html><html><head><title>Volatile Noise Page</title></head>"
                    "<body><h1>Stable Report</h1>"
                    "<p>Core benchmark methodology remains identical across runs.</p>"
                    f"<p>Generated at 2026-12-07T06:00:{seq_num:02d}Z nonce=abc{seq_num:04d} views: {100 + seq_num}</p>"
                    "</body></html>"
                ).encode("utf-8")
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/etag":
                etag = '"v1-stable-etag"'
                if self.headers.get("If-None-Match") == etag:
                    self._send_bytes(
                        304,
                        b"",
                        "text/html; charset=utf-8",
                        extra_headers={"ETag": etag},
                    )
                    return
                html = (
                    b"<!doctype html><html><head><title>ETag Page</title></head>"
                    b"<body><h1>Cached Resource</h1><p>Initial body payload.</p></body></html>"
                )
                self._send_bytes(
                    200,
                    html,
                    "text/html; charset=utf-8",
                    extra_headers={"ETag": etag, "Last-Modified": "Mon, 07 Dec 2026 05:00:00 GMT"},
                )
                return

            if self.path == "/small":
                html = b"<html><head><title>Small</title></head><body><p>Small page</p></body></html>"
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/medium":
                block = b"<p>" + (b"Medium payload text block. " * 20) + b"</p>"
                html = b"<html><head><title>Medium</title></head><body>" + (block * 380) + b"</body></html>"
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/big":
                block = b"<p>" + (b"Large payload block for uneven scheduling test. " * 20) + b"</p>"
                html = b"<html><head><title>Big</title></head><body>" + (block * 5200) + b"</body></html>"
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/huge":
                total_size = 50 * 1024 * 1024
                header = b"<html><head><title>Huge Stream</title></head><body><p>"
                chunk = b"H" * 65536
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(total_size))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(header)
                    sent = len(header)
                    while sent < total_size:
                        to_send = min(len(chunk), total_size - sent)
                        self.wfile.write(chunk[:to_send])
                        sent += to_send
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    pass
                return

            if self.path == "/slow-drip":
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(b"<html><head><title>Drip</title></head><body>")
                    self.wfile.flush()
                    for _ in range(30):
                        time.sleep(0.08)
                        self.wfile.write(b"drip ")
                        self.wfile.flush()
                    self.wfile.write(b"</body></html>")
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    pass
                return

            if self.path == "/site/index":
                html = (
                    b"<html><head><title>Site Index</title></head><body>"
                    b"<a href='/site/a'>Go A</a>"
                    b"<a href='/site/index#section1'>Self Fragment</a>"
                    b"<a href='/site/manual.pdf'>Skip PDF</a>"
                    b"<a href='https://external.example.com/outside'>External</a>"
                    b"</body></html>"
                )
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/site/a":
                html = (
                    b"<html><head><title>Page A</title></head><body>"
                    b"<a href='/site/b'>Go B</a>"
                    b"<a href='/site/index'>Back Index</a>"
                    b"</body></html>"
                )
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/site/b":
                html = (
                    b"<html><head><title>Page B</title></head><body>"
                    b"<a href='/site/c'>Go C</a>"
                    b"<a href='/site/a'>Back A</a>"
                    b"</body></html>"
                )
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            if self.path == "/site/c":
                html = b"<html><head><title>Page C</title></head><body>Leaf</body></html>"
                self._send_bytes(200, html, "text/html; charset=utf-8")
                return

            self._send_bytes(404, b"Not Found", "text/plain")

    return TestHandler


@pytest.fixture(scope="module")
def local_server() -> Iterator[LocalServerHandle]:
    """Start a local HTTP server for the test module and shut it down cleanly."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = server.server_address[1]
    handle = LocalServerHandle(server=server, base_url=f"http://127.0.0.1:{port}")
    server.RequestHandlerClass = _make_handler(handle)

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield handle
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
