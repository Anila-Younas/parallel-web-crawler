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


def crawl_entries_sequential(
    entries: Sequence[UrlEntry],
    *,
    timeout: float = DEFAULT_TIMEOUT,
    min_delay: float = DEFAULT_DELAY,
    max_retries: int = DEFAULT_RETRIES,
    respect_robots: bool = True,
    user_agent: str = DEFAULT_USER_AGENT,
    save_html: bool = False,
) -> list[CrawlResult]:
    """Crawl pre-loaded URL entries one by one on the calling thread."""
    if not entries:
        return []

    robots_cache = RobotsPolicyCache(user_agent=user_agent)
    rate_limiter = HostRateLimiter()
    results: list[CrawlResult] = []

    with requests.Session() as session:
        for entry in entries:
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
            )
            results.append(record)

    return results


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
) -> list[CrawlResult]:
    """Load URLs from input_path, crawl sequentially, and write CSV/JSONL outputs."""
    entries = load_urls(input_path)
    results = crawl_entries_sequential(
        entries,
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
    )
    elapsed = time.perf_counter() - start
    print(build_cli_summary(results, elapsed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
