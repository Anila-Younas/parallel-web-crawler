"""Sequential baseline web crawler using requests and BeautifulSoup.

Reference note:
    Reuses a single requests.Session across requests for connection pooling,
    adapted from the single-threaded baseline pattern in
    references/erikvanzijst-gist/st.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

import requests

from crawler.common import (
    DEFAULT_DELAY,
    DEFAULT_DEPTH,
    DEFAULT_MAX_PAGES,
    DEFAULT_MAX_PER_HOST,
    DEFAULT_RETRIES,
    DEFAULT_TIMEOUT,
    DEFAULT_USER_AGENT,
    CrawlResult,
    HostRateLimiter,
    RobotsPolicyCache,
    UrlEntry,
    build_cli_summary,
    build_next_bfs_frontier,
    crawl_url,
    load_urls,
    prepare_bfs_state,
    write_crawl_outputs,
)
from crawler.render import (
    DEFAULT_RENDER_MODE,
    DEFAULT_RENDER_WORKERS,
    RENDER_MODES,
    RenderManager,
)


def crawl_entries_sequential(
    entries: Sequence[UrlEntry],
    *,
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
) -> list[CrawlResult]:
    """Crawl URL entries sequentially, optionally expanding links via level-by-level BFS."""
    if max_depth < 0:
        raise ValueError("max_depth must be >= 0")
    if max_pages < 1:
        raise ValueError("max_pages must be >= 1")
    if max_per_host < 1:
        raise ValueError("max_per_host must be >= 1")
    if render_mode not in RENDER_MODES:
        raise ValueError(f"Unsupported render_mode {render_mode!r}; expected {RENDER_MODES}")
    if not entries:
        return []

    robots_cache = RobotsPolicyCache(user_agent=user_agent)
    rate_limiter = HostRateLimiter()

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

    with (
        requests.Session() as session,
        RenderManager(render_workers=render_workers) as render_manager,
    ):
        for depth in range(max_depth + 1):
            if not frontier:
                break
            level_results: list[CrawlResult] = []
            for entry in frontier:
                record = crawl_url(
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
                )
                level_results.append(record)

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

    return all_results


def crawl_sequential(
    input_path: str | Path,
    output_path: str | Path = "results.csv",
    *,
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
) -> list[CrawlResult]:
    """Load URLs from input_path, crawl sequentially (optionally BFS), and write outputs."""
    entries = load_urls(input_path)
    results = crawl_entries_sequential(
        entries,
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
        description="Sequential baseline web crawler (CSC-440)."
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
    """CLI entrypoint for the sequential crawler."""
    args = _build_arg_parser().parse_args(argv)
    start = time.perf_counter()
    results = crawl_sequential(
        args.input_file,
        args.output,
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
    )
    elapsed = time.perf_counter() - start
    print(build_cli_summary(results, elapsed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
