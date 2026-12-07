"""Parallel multithreaded web crawler using concurrent.futures.ThreadPoolExecutor.

Reference notes:
- ThreadPoolExecutor setup adapted from
  references/10elements-crawler/crawler_concurrent.py and
  references/erikvanzijst-gist/mt.py.
- Unlike references/erikvanzijst-gist/mt.py (which shares one requests.Session
  and mutates shared state under a lock), each worker thread uses its own
  thread-local requests.Session and returns a single immutable CrawlResult.
  The main thread collects all futures, indexes results in deterministic order,
  and writes CSV/JSONL/HTML files once at the end.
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
    DEFAULT_RETRIES,
    DEFAULT_TIMEOUT,
    DEFAULT_USER_AGENT,
    CrawlResult,
    HostRateLimiter,
    RobotsPolicyCache,
    UrlEntry,
    build_cli_summary,
    crawl_url,
    load_urls,
    write_crawl_outputs,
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
) -> list[CrawlResult]:
    """Crawl pre-loaded URL entries concurrently using a thread pool.

    Workers never write to CSV/JSONL/HTML or shared result lists; each worker
    returns one immutable CrawlResult and the main thread places records in order.
    """
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    if max_workers > 8:
        raise ValueError("max_workers must not exceed 8")
    if not entries:
        return []

    robots_cache = RobotsPolicyCache(user_agent=user_agent)
    rate_limiter = HostRateLimiter()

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
        )

    ordered_results: list[CrawlResult | None] = [None] * len(entries)

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_index = {
                executor.submit(_worker, entry): idx
                for idx, entry in enumerate(entries)
            }
            for future in as_completed(future_to_index):
                record = future.result()
                ordered_results[future_to_index[future]] = record
    finally:
        for session in created_sessions:
            session.close()

    return [record for record in ordered_results if record is not None]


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
) -> list[CrawlResult]:
    """Load URLs from input_path, crawl in parallel, and write CSV/JSONL outputs once."""
    entries = load_urls(input_path)
    results = crawl_entries_parallel(
        entries,
        max_workers=max_workers,
        timeout=timeout,
        min_delay=min_delay,
        max_retries=max_retries,
        respect_robots=respect_robots,
        user_agent=user_agent,
        save_html=save_html,
    )
    write_crawl_outputs(
        output_path,
        results,
        pages_jsonl_path=pages_jsonl_path,
        save_html=save_html,
        html_dir=html_dir,
    )
    return results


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
    )
    elapsed = time.perf_counter() - start
    print(build_cli_summary(results, elapsed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
