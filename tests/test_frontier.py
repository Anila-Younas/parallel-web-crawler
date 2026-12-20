"""Tests for the Mercator-style streaming frontier and priority scheduling."""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from crawler.common import UrlEntry
from crawler.events import EventEmitter
from crawler.frontier import MercatorFrontier, compute_url_priority
from crawler.parallel import crawl_entries_parallel, crawl_parallel
from crawler.sequential import crawl_entries_sequential


def _start_concurrency_probe_server() -> tuple[ThreadingHTTPServer, dict[str, int], str]:
    lock = threading.Lock()
    state = {"active": 0, "max_active": 0, "requests": 0}

    class ProbeHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/robots.txt":
                body = b"User-agent: *\nAllow: /\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            with lock:
                state["active"] += 1
                state["requests"] += 1
                if state["active"] > state["max_active"]:
                    state["max_active"] = state["active"]
            try:
                time.sleep(0.08)
                body = (
                    f"<html><head><title>Probe {self.path}</title></head>"
                    f"<body><p>Payload for {self.path}</p></body></html>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            finally:
                with lock:
                    state["active"] -= 1

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), ProbeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    return server, state, base_url


def test_mercator_frontier_respects_per_host_limit_delay_and_priority() -> None:
    frontier = MercatorFrontier(
        priority_mode="score",
        per_host_concurrency=1,
        min_delay=0.5,
        seed_hosts={"a.local", "b.local"},
        focus_keywords=("research",),
    )
    frontier.push(UrlEntry(id=1, url="http://a.local/general?q=1&p=2", depth=1))
    frontier.push(UrlEntry(id=2, url="http://a.local/about", depth=1))
    frontier.push(UrlEntry(id=3, url="http://b.local/research/paper", depth=1))

    # Best score is b.local/research/paper (+25 keyword +15 same_domain -10 depth)
    first = frontier.pop_ready(now=0.0)
    assert first is not None and first.url == "http://b.local/research/paper"

    # b.local is in flight; a.local is ready and picks /about (higher score than query URL)
    second = frontier.pop_ready(now=0.0)
    assert second is not None and second.url == "http://a.local/about"

    # Both hosts now at per_host_concurrency=1; nothing ready even though a.local still has id=1
    assert frontier.pop_ready(now=0.1) is None

    # Mark a.local done at 0.1; min_delay=0.5 means next_allowed is 0.5
    frontier.mark_done("a.local", now=0.1)
    assert frontier.pop_ready(now=0.2) is None
    assert frontier.next_ready_time() == 0.5

    third = frontier.pop_ready(now=0.5)
    assert third is not None and third.url == "http://a.local/general?q=1&p=2"
    frontier.mark_done("b.local", now=0.5)
    frontier.mark_done("a.local", now=0.55)
    assert frontier.is_exhausted()

    # Priority helper checks
    high_tier, high_score = compute_url_priority(
        "http://a.local/research", depth=0, seed_hosts={"a.local"}, focus_keywords=("research",)
    )
    low_tier, low_score = compute_url_priority(
        "http://other.local/page?a=1&b=2&c=3", depth=3, seed_hosts={"a.local"}, focus_keywords=("research",)
    )
    assert high_tier > low_tier and high_score > low_score


def test_streaming_equals_level_url_set_and_handles_cycles(local_server, tmp_path: Path) -> None:
    urls_file = tmp_path / "seeds.txt"
    urls_file.write_text(f"{local_server.base_url}/site/index\n", encoding="utf-8")

    level_seq = crawl_entries_sequential(
        [UrlEntry(id=1, url=f"{local_server.base_url}/site/index")],
        min_delay=0.0,
        max_depth=3,
        max_pages=20,
        frontier_mode="level",
    )
    stream_seq = crawl_entries_sequential(
        [UrlEntry(id=1, url=f"{local_server.base_url}/site/index")],
        min_delay=0.0,
        max_depth=3,
        max_pages=20,
        frontier_mode="streaming",
    )
    stream_par = crawl_parallel(
        urls_file,
        tmp_path / "stream_par.csv",
        max_workers=4,
        min_delay=0.0,
        max_depth=3,
        max_pages=20,
        frontier_mode="streaming",
    )

    expected_urls = [
        f"{local_server.base_url}/site/index",
        f"{local_server.base_url}/site/a",
        f"{local_server.base_url}/site/b",
        f"{local_server.base_url}/site/c",
    ]
    assert [r.url for r in level_seq] == expected_urls
    assert {r.url for r in stream_seq} == set(expected_urls)
    assert {r.url for r in stream_par} == set(expected_urls)
    assert len(stream_par) == len(expected_urls)  # cycles produced no duplicates

    # Depth/title/hash fields must match between level and streaming
    by_url_level = {r.url: r for r in level_seq}
    for r in stream_par:
        ref = by_url_level[r.url]
        assert r.title == ref.title
        assert r.status == ref.status
        assert r.content_hash == ref.content_hash
        assert r.link_count == ref.link_count


def test_streaming_respects_max_pages_max_depth_and_score_priority(local_server) -> None:
    emitter = EventEmitter()
    results = crawl_entries_parallel(
        [UrlEntry(id=1, url=f"{local_server.base_url}/site/index")],
        max_workers=3,
        min_delay=0.0,
        max_depth=2,
        max_pages=3,
        frontier_mode="streaming",
        priority_mode="score",
        focus_keywords=("site",),
        on_event=emitter,
    )
    assert len(results) == 3
    assert all(r.depth <= 2 for r in results)
    assert len({r.url for r in results}) == 3
    started = [e for e in emitter.history() if e["type"] == "run_started"]
    assert started and started[0]["frontier_mode"] == "streaming"


def test_streaming_per_host_concurrency_and_polite_delay() -> None:
    server, state, base_url = _start_concurrency_probe_server()
    try:
        entries = [UrlEntry(id=i + 1, url=f"{base_url}/p{i}") for i in range(4)]

        # Cap at 1 concurrent request per host despite 4 pool workers
        t0 = time.monotonic()
        res_single = crawl_entries_parallel(
            entries,
            max_workers=4,
            min_delay=0.05,
            frontier_mode="streaming",
            per_host_concurrency=1,
        )
        elapsed_single = time.monotonic() - t0
        assert len(res_single) == 4
        assert state["max_active"] == 1
        assert elapsed_single >= 0.14  # at least 3 delays * 0.05s

        # Reset counter and allow 2 concurrent requests per host with 0 delay
        state["active"] = 0
        state["max_active"] = 0
        res_double = crawl_entries_parallel(
            entries,
            max_workers=4,
            min_delay=0.0,
            frontier_mode="streaming",
            per_host_concurrency=2,
        )
        assert len(res_double) == 4
        assert state["max_active"] == 2
    finally:
        server.shutdown()
        server.server_close()
