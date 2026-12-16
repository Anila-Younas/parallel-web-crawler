"""Tiny hand-built local site for boundary cases and streaming-frontier counterexamples.

Routes are fixed so outcomes are deterministic; only the deliberately slow
route uses latency, and the gap (``SLOW_S``) is large compared with loopback
round-trips so completion order is predictable.

Graph used for the streaming-vs-level claims (all on one host)::

    /g/s  -> /g/a (slow), /g/b
    /g/a  -> /g/x, /g/y          (slow: answers after SLOW_S)
    /g/b  -> /g/c
    /g/c  -> /g/x
    /g/x, /g/y -> leaves

``/h/*`` mirrors the same graph without the slow route.

Level BFS (barrier per depth): depth1 = {a, b}; depth2 = {x, y (from a), c
(from b)} in that order, so x has depth 2 and parent a.
Streaming with >= 2 workers: b and then c finish while a is still sleeping,
so x is first discovered from c and recorded at depth 3 with parent c; with
max_pages = 4 streaming admits {s, a, b, c} whereas level BFS admits
{s, a, b, x}.
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SLOW_S = 0.8
HANG_S = 3.0


def _html(title: str, links: list[str], body: str = "") -> bytes:
    anchors = "".join(f"<a href='{href}'>{href}</a>" for href in links)
    return (
        f"<!doctype html><html lang='en'><head><title>{title}</title></head>"
        f"<body><h1>{title}</h1><p>{body or title + ' body text for verification.'}</p>"
        f"{anchors}</body></html>"
    ).encode("utf-8")


ROUTES: dict[str, tuple[int, float, bytes, str]] = {
    # path: (status, delay_s, body, content_type)
    "/robots.txt": (200, 0.0, b"User-agent: *\nDisallow: /private\n", "text/plain"),
    "/ok/one": (200, 0.0, _html("One", ["/ok/two"]), "text/html; charset=utf-8"),
    "/ok/two": (200, 0.0, _html("Two", ["/ok/one"]), "text/html; charset=utf-8"),
    "/err/404": (404, 0.0, b"<html><body>Not Found</body></html>", "text/html"),
    "/err/500": (500, 0.0, b"<html><body>boom</body></html>", "text/html"),
    "/hang": (200, HANG_S, _html("Hang", []), "text/html; charset=utf-8"),
    "/json": (200, 0.0, b'{"k": 1}', "application/json"),
    "/private/page": (200, 0.0, _html("Private", []), "text/html; charset=utf-8"),
    "/g/s": (200, 0.0, _html("S", ["/g/a", "/g/b"]), "text/html; charset=utf-8"),
    "/g/a": (200, SLOW_S, _html("A", ["/g/x", "/g/y"]), "text/html; charset=utf-8"),
    "/g/b": (200, 0.0, _html("B", ["/g/c"]), "text/html; charset=utf-8"),
    "/g/c": (200, 0.0, _html("C", ["/g/x"]), "text/html; charset=utf-8"),
    "/g/x": (200, 0.0, _html("X", []), "text/html; charset=utf-8"),
    "/g/y": (200, 0.0, _html("Y", []), "text/html; charset=utf-8"),
}
# /h/* is the same graph with no slow route (fast level-BFS limit checks).
ROUTES.update(
    {
        path.replace("/g/", "/h/", 1): (
            status,
            0.0,
            body.replace(b"/g/", b"/h/"),
            ctype,
        )
        for path, (status, _delay, body, ctype) in list(ROUTES.items())
        if path.startswith("/g/")
    }
)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        route = ROUTES.get(self.path)
        if route is None:
            status, delay, body, ctype = 404, 0.0, b"Not Found", "text/plain"
        else:
            status, delay, body, ctype = route
        if delay:
            time.sleep(delay)
        try:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


class EdgeSite:
    """Context manager running the edge-case routes on an ephemeral loopback port."""

    def __enter__(self) -> EdgeSite:
        self.server = _Server(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def url(self, path: str) -> str:
        return self.base_url + path
