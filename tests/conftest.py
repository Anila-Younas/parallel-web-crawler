"""Pytest fixtures providing a local multithreaded HTTP server for deterministic tests."""

from __future__ import annotations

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
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record_path(self, path: str) -> None:
        with self._lock:
            self.requested_paths.append(path)

    def next_flaky_attempt(self, key: str) -> int:
        with self._lock:
            attempt = self.flaky_attempts.get(key, 0) + 1
            self.flaky_attempts[key] = attempt
            return attempt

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
        ) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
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
