"""Parallel multithreaded web crawler using concurrent.futures.ThreadPoolExecutor.

Reference notes:
- ThreadPoolExecutor setup adapted from
  references/10elements-crawler/crawler_concurrent.py and
  references/erikvanzijst-gist/mt.py.
- Unlike references/erikvanzijst-gist/mt.py (which shares one requests.Session
  and mutates shared state under a lock), each worker thread uses its own
  thread-local requests.Session and returns a single immutable CrawlResult.
  Only the main thread owns the visited set, the BFS frontier, deterministic
  ordering, snapshot reads/writes, and final CSV/JSONL/HTML file writing.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Sequence

import requests

from crawler.common import (
    DEFAULT_DELAY,
    DEFAULT_DEPTH,
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_PAGES,
    DEFAULT_MAX_PER_HOST,
    DEFAULT_RETRIES,
    DEFAULT_SCHEDULE,
    DEFAULT_STABILITY_DELAY,
    DEFAULT_TIMEOUT,
    DEFAULT_USER_AGENT,
    SCHEDULE_STRATEGIES,
    CrawlResult,
    HostRateLimiter,
    RobotsPolicyCache,
    SnapshotHint,
    UrlEntry,
    build_cli_summary,
    build_next_bfs_frontier,
    compute_worker_metrics,
    crawl_url,
    load_urls,
    order_entries_for_largest_first,
    prepare_bfs_state,
    run_monitored_crawl,
)
from crawler.events import EventCallback, EventEmitter, emit_event
from crawler.render import (
    DEFAULT_RENDER_MODE,
    DEFAULT_RENDER_WORKERS,
    RENDER_MODES,
    RenderManager,
)


def crawl_entries_parallel(
    entries: Sequence[UrlEntry],
    *,
    max_workers: int = 4,
    timeout: float = DEFAULT_TIMEOUT,
    min_delay: float = DEFAULT_DELAY,
    max_retries: int = DEFAULT_RETRIES,
    respect_robots: bool = True,
    user_agent: str = DEFAULT_USER_AGENT,
    save_html: bool = False,
    max_depth: int = DEFAULT_DEPTH,
    max_pages: int = DEFAULT_MAX_PAGES,
    same_domain: bool = True,
    max_per_host: int = DEFAULT_MAX_PER_HOST,
    render_mode: str = DEFAULT_RENDER_MODE,
    render_workers: int = DEFAULT_RENDER_WORKERS,
    snapshot_hints: dict[str, SnapshotHint] | None = None,
    stability_check: bool = False,
    stability_delay: float = DEFAULT_STABILITY_DELAY,
    max_bytes: int = DEFAULT_MAX_BYTES,
    schedule: str = DEFAULT_SCHEDULE,
    size_hints: dict[str, int] | None = None,
    on_event: EventCallback | EventEmitter | None = None,
) -> list[CrawlResult]:
    """Crawl URL entries concurrently using ThreadPoolExecutor and level-by-level BFS.

    Workers never write to CSV/JSONL/HTML or mutate shared visited/frontier state.
    Only the main thread collects results, updates visited, builds the next BFS
    frontier in deterministic discovery order, and writes output files once.
    """
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    if max_workers > 8:
        raise ValueError("max_workers must not exceed 8")
    if max_depth < 0:
        raise ValueError("max_depth must be >= 0")
    if max_pages < 1:
        raise ValueError("max_pages must be >= 1")
    if max_per_host < 1:
        raise ValueError("max_per_host must be >= 1")
    if render_mode not in RENDER_MODES:
        raise ValueError(f"Unsupported render_mode {render_mode!r}; expected {RENDER_MODES}")
    if schedule not in SCHEDULE_STRATEGIES:
        raise ValueError(
            f"Unsupported schedule {schedule!r}; expected {SCHEDULE_STRATEGIES}"
        )
    if not entries:
        return []

    robots_cache = RobotsPolicyCache(user_agent=user_agent)
    rate_limiter = HostRateLimiter()
    render_manager = RenderManager(render_workers=render_workers)

    thread_local = threading.local()
    sessions_lock = threading.Lock()
    created_sessions: list[requests.Session] = []

    def _get_thread_session() -> requests.Session:
        session = getattr(thread_local, "session", None)
        if session is None:
            session = requests.Session()
            thread_local.session = session
            with sessions_lock:
                created_sessions.append(session)
        return session

    run_t0 = (
        on_event.start_perf
        if isinstance(on_event, EventEmitter)
        else time.perf_counter()
    )
    emit_event(
        on_event,
        "run_started",
        run_start_perf=run_t0,
        mode="parallel",
        workers=max_workers,
        frontier_mode="level",
        schedule=schedule,
        total_seeds=len(entries),
        max_depth=max_depth,
        max_pages=max_pages,
    )

    def _worker(entry: UrlEntry) -> CrawlResult:
        session = _get_thread_session()
        return crawl_url(
            entry,
            session=session,
            timeout=timeout,
            min_delay=min_delay,
            max_retries=max_retries,
            respect_robots=respect_robots,
            robots_cache=robots_cache,
            rate_limiter=rate_limiter,
            user_agent=user_agent,
            save_html=save_html,
            render_mode=render_mode,
            render_manager=render_manager,
            snapshot_hint=(snapshot_hints.get(entry.url) if snapshot_hints else None),
            stability_check=stability_check,
            stability_delay=stability_delay,
            max_bytes=max_bytes,
            on_event=on_event,
            run_start_perf=run_t0,
        )

    def _worker_chunk(chunk: Sequence[tuple[int, UrlEntry]]) -> list[tuple[int, CrawlResult]]:
        return [(idx, _worker(entry)) for idx, entry in chunk]

    if max_depth == 0:
        frontier = list(entries)
        visited: set[str] = set()
        seed_hosts: set[str] = set()
        host_counts: dict[str, int] = {}
    else:
        frontier, visited, seed_hosts, host_counts = prepare_bfs_state(
            entries, max_pages=max_pages, max_per_host=max_per_host
        )

    all_results: list[CrawlResult] = []

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for depth in range(max_depth + 1):
                if not frontier:
                    break
                emit_event(
                    on_event,
                    "frontier_stats",
                    run_start_perf=run_t0,
                    depth=depth,
                    visited=len(visited),
                    queued=len(frontier),
                    in_flight=0,
                    completed=len(all_results),
                )
                ordered_level: list[CrawlResult | None] = [None] * len(frontier)

                if schedule == "static-chunks":
                    num_chunks = min(max_workers, len(frontier))
                    indexed = list(enumerate(frontier))
                    chunks = [indexed[i::num_chunks] for i in range(num_chunks)]
                    chunk_futures = [executor.submit(_worker_chunk, ch) for ch in chunks]
                    for future in as_completed(chunk_futures):
                        for idx, record in future.result():
                            ordered_level[idx] = record
                else:
                    if schedule == "largest-first":
                        submission_pairs = order_entries_for_largest_first(
                            frontier,
                            snapshot_hints=snapshot_hints,
                            size_hints=size_hints,
                        )
                    else:
                        submission_pairs = list(enumerate(frontier))

                    future_to_index = {
                        executor.submit(_worker, entry): orig_idx
                        for orig_idx, entry in submission_pairs
                    }
                    for future in as_completed(future_to_index):
                        record = future.result()
                        ordered_level[future_to_index[future]] = record

                level_results = [r for r in ordered_level if r is not None]
                all_results.extend(level_results)

                if depth >= max_depth or len(all_results) >= max_pages:
                    break

                frontier = build_next_bfs_frontier(
                    level_results,
                    next_depth=depth + 1,
                    next_id_start=len(all_results) + 1,
                    visited=visited,
                    seed_hosts=seed_hosts,
                    host_counts=host_counts,
                    max_pages=max_pages,
                    same_domain=same_domain,
                    max_per_host=max_per_host,
                )
    finally:
        render_manager.close()
        for session in created_sessions:
            session.close()

    elapsed = time.perf_counter() - run_t0
    metrics = compute_worker_metrics(all_results, elapsed, max_workers)
    emit_event(
        on_event,
        "run_finished",
        run_start_perf=run_t0,
        total=len(all_results),
        succeeded=sum(1 for r in all_results if not r.error),
        failed=sum(1 for r in all_results if r.error),
        elapsed_s=round(elapsed, 6),
        workers=max_workers,
        utilization=metrics["utilization"],
        imbalance=metrics["imbalance"],
        per_worker_busy_s=metrics["per_worker_busy_s"],
    )
    return all_results


def crawl_parallel(
    input_path: str | Path,
    output_path: str | Path = "results.csv",
    *,
    max_workers: int = 4,
    timeout: float = DEFAULT_TIMEOUT,
    min_delay: float = DEFAULT_DELAY,
    max_retries: int = DEFAULT_RETRIES,
    respect_robots: bool = True,
    user_agent: str = DEFAULT_USER_AGENT,
    pages_jsonl_path: str | Path | None = None,
    save_html: bool = False,
    html_dir: str | Path | None = None,
    max_depth: int = DEFAULT_DEPTH,
    max_pages: int = DEFAULT_MAX_PAGES,
    same_domain: bool = True,
    max_per_host: int = DEFAULT_MAX_PER_HOST,
    render_mode: str = DEFAULT_RENDER_MODE,
    render_workers: int = DEFAULT_RENDER_WORKERS,
    snapshot_dir: str | Path | None = None,
    changes_csv_path: str | Path | None = None,
    stability_check: bool = False,
    stability_delay: float = DEFAULT_STABILITY_DELAY,
    monitor_runs: int = 1,
    monitor_interval: float = 0.0,
    max_bytes: int = DEFAULT_MAX_BYTES,
    schedule: str = DEFAULT_SCHEDULE,
    size_hints: dict[str, int] | None = None,
    on_event: EventCallback | EventEmitter | None = None,
) -> list[CrawlResult]:
    """Load URLs from input_path, crawl in parallel (optionally BFS/monitored), and write outputs."""
    entries = load_urls(input_path)
    return run_monitored_crawl(
        entries,
        lambda hints: crawl_entries_parallel(
            entries,
            max_workers=max_workers,
            timeout=timeout,
            min_delay=min_delay,
            max_retries=max_retries,
            respect_robots=respect_robots,
            user_agent=user_agent,
            save_html=save_html,
            max_depth=max_depth,
            max_pages=max_pages,
            same_domain=same_domain,
            max_per_host=max_per_host,
            render_mode=render_mode,
            render_workers=render_workers,
            snapshot_hints=hints,
            stability_check=stability_check,
            stability_delay=stability_delay,
            max_bytes=max_bytes,
            schedule=schedule,
            size_hints=size_hints,
            on_event=on_event,
        ),
        output_path,
        snapshot_dir=snapshot_dir,
        changes_csv_path=changes_csv_path,
        pages_jsonl_path=pages_jsonl_path,
        save_html=save_html,
        html_dir=html_dir,
        monitor_runs=monitor_runs,
        monitor_interval=monitor_interval,
        on_event=on_event,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parallel multithreaded web crawler using ThreadPoolExecutor (CSC-440)."
    )
    parser.add_argument("input_file", help="Path to text file of URLs (one per line).")
    parser.add_argument(
        "-o",
        "--output",
        default="results.csv",
        help="Output CSV file path (default: results.csv).",
    )
    parser.add_argument(
        "--pages-jsonl",
        default=None,
        help="Output JSONL path for full page records (default: pages.jsonl next to CSV).",
    )
    parser.add_argument(
        "--save-html",
        action="store_true",
        help="Save raw HTML files into a pages/ folder next to the CSV output.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_DEPTH,
        help=f"BFS link-following depth (default: {DEFAULT_DEPTH}, seed URLs only).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=DEFAULT_MAX_PAGES,
        help=f"Maximum total pages to crawl in BFS mode (default: {DEFAULT_MAX_PAGES}).",
    )
    parser.add_argument(
        "--same-domain",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restrict discovered BFS links to seed hostnames (default: enabled).",
    )
    parser.add_argument(
        "--max-per-host",
        type=int,
        default=DEFAULT_MAX_PER_HOST,
        help=f"Maximum URLs queued per host in BFS mode (default: {DEFAULT_MAX_PER_HOST}).",
    )
    parser.add_argument(
        "--render",
        choices=list(RENDER_MODES),
        default=DEFAULT_RENDER_MODE,
        help=f"Playwright JS rendering fallback mode (default: {DEFAULT_RENDER_MODE}).",
    )
    parser.add_argument(
        "--render-workers",
        type=int,
        default=DEFAULT_RENDER_WORKERS,
        help=f"Max concurrent browser renders via semaphore (default: {DEFAULT_RENDER_WORKERS}).",
    )
    parser.add_argument(
        "--snapshot-dir",
        default=None,
        help="Directory for storing URL snapshots and writing changes.csv.",
    )
    parser.add_argument(
        "--stability-check",
        action="store_true",
        help="Fetch each page twice (~1s apart) to detect volatile content.",
    )
    parser.add_argument(
        "--monitor-runs",
        type=int,
        default=1,
        help="Number of monitoring crawl runs over the URLs (default: 1).",
    )
    parser.add_argument(
        "--monitor-interval",
        type=float,
        default=0.0,
        help="Seconds to wait between --monitor-runs passes (default: 0.0).",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help=f"Maximum response bytes streamed per page (default: {DEFAULT_MAX_BYTES}).",
    )
    parser.add_argument(
        "--schedule",
        choices=list(SCHEDULE_STRATEGIES),
        default=DEFAULT_SCHEDULE,
        help=f"Worker scheduling strategy (default: {DEFAULT_SCHEDULE}).",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=4,
        help="Number of ThreadPoolExecutor worker threads, max 8 (default: 4).",
    )
    parser.add_argument(
        "-t",
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT}).",
    )
    parser.add_argument(
        "-d",
        "--delay",
        type=float,
        default=DEFAULT_DELAY,
        help=f"Minimum polite delay per host in seconds (default: {DEFAULT_DELAY}).",
    )
    parser.add_argument(
        "-r",
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help=f"Maximum retries for transient errors/5xx (default: {DEFAULT_RETRIES}).",
    )
    parser.add_argument(
        "--no-robots",
        action="store_true",
        help="Disable robots.txt checks (enabled by default).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the parallel crawler."""
    args = _build_arg_parser().parse_args(argv)
    start = time.perf_counter()
    results = crawl_parallel(
        args.input_file,
        args.output,
        max_workers=args.workers,
        timeout=args.timeout,
        min_delay=args.delay,
        max_retries=args.retries,
        respect_robots=not args.no_robots,
        pages_jsonl_path=args.pages_jsonl,
        save_html=args.save_html,
        max_depth=args.depth,
        max_pages=args.max_pages,
        same_domain=args.same_domain,
        max_per_host=args.max_per_host,
        render_mode=args.render,
        render_workers=args.render_workers,
        snapshot_dir=args.snapshot_dir,
        stability_check=args.stability_check,
        monitor_runs=args.monitor_runs,
        monitor_interval=args.monitor_interval,
        max_bytes=args.max_bytes,
        schedule=args.schedule,
    )
    elapsed = time.perf_counter() - start
    metrics = compute_worker_metrics(results, elapsed, args.workers)
    print(build_cli_summary(results, elapsed))
    print(
        f"Worker metrics ({args.schedule}, p={args.workers}): "
        f"utilization={metrics['utilization']:.1%}, imbalance={metrics['imbalance']:.2f}x"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
