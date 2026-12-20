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
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_PAGES,
    DEFAULT_MAX_PER_HOST,
    DEFAULT_RETRIES,
    DEFAULT_STABILITY_DELAY,
    DEFAULT_TIMEOUT,
    DEFAULT_USER_AGENT,
    CrawlResult,
    HostRateLimiter,
    RobotsPolicyCache,
    SnapshotHint,
    UrlEntry,
    admit_links_for_record,
    build_cli_summary,
    build_next_bfs_frontier,
    compute_worker_metrics,
    crawl_url,
    load_urls,
    prepare_bfs_state,
    run_monitored_crawl,
)
from crawler.events import EventCallback, EventEmitter, emit_event
from crawler.frontier import (
    DEFAULT_FRONTIER_MODE,
    DEFAULT_PER_HOST_CONCURRENCY,
    DEFAULT_PRIORITY_MODE,
    FRONTIER_MODES,
    PRIORITY_MODES,
    MercatorFrontier,
    compute_url_priority,
    host_key_for_url,
    parse_focus_keywords,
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
    snapshot_hints: dict[str, SnapshotHint] | None = None,
    stability_check: bool = False,
    stability_delay: float = DEFAULT_STABILITY_DELAY,
    max_bytes: int = DEFAULT_MAX_BYTES,
    frontier_mode: str = DEFAULT_FRONTIER_MODE,
    per_host_concurrency: int = DEFAULT_PER_HOST_CONCURRENCY,
    priority_mode: str = DEFAULT_PRIORITY_MODE,
    focus_keywords: Sequence[str] | str | None = None,
    on_event: EventCallback | EventEmitter | None = None,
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
    if frontier_mode not in FRONTIER_MODES:
        raise ValueError(
            f"Unsupported frontier_mode {frontier_mode!r}; expected {FRONTIER_MODES}"
        )
    if per_host_concurrency < 1:
        raise ValueError("per_host_concurrency must be >= 1")
    if priority_mode not in PRIORITY_MODES:
        raise ValueError(
            f"Unsupported priority_mode {priority_mode!r}; expected {PRIORITY_MODES}"
        )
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
    run_t0 = (
        on_event.start_perf
        if isinstance(on_event, EventEmitter)
        else time.perf_counter()
    )
    emit_event(
        on_event,
        "run_started",
        run_start_perf=run_t0,
        mode="sequential",
        workers=1,
        frontier_mode=frontier_mode,
        priority_mode=priority_mode,
        per_host_concurrency=per_host_concurrency,
        schedule="sequential",
        total_seeds=len(entries),
        max_depth=max_depth,
        max_pages=max_pages,
    )

    parsed_keywords = parse_focus_keywords(focus_keywords)

    def _prioritize_level(items: list[UrlEntry]) -> list[UrlEntry]:
        if priority_mode != "score":
            return items
        return sorted(
            items,
            key=lambda e: (
                -compute_url_priority(
                    e.url,
                    depth=e.depth,
                    seed_hosts=seed_hosts,
                    focus_keywords=parsed_keywords,
                )[0],
                -compute_url_priority(
                    e.url,
                    depth=e.depth,
                    seed_hosts=seed_hosts,
                    focus_keywords=parsed_keywords,
                )[1],
                e.depth,
                e.id,
            ),
        )

    with (
        requests.Session() as session,
        RenderManager(render_workers=render_workers) as render_manager,
    ):
        if frontier_mode == "streaming":
            mercator = MercatorFrontier(
                priority_mode=priority_mode,
                per_host_concurrency=per_host_concurrency,
                min_delay=min_delay,
                seed_hosts=seed_hosts,
                focus_keywords=parsed_keywords,
            )
            mercator.push_many(frontier)
            admitted_count = len(frontier)
            next_id = len(frontier) + 1

            while not mercator.is_exhausted():
                entry = mercator.pop_ready(time.monotonic())
                if entry is None:
                    wake_at = mercator.next_ready_time()
                    if wake_at is None:
                        break
                    wait_s = max(0.0, wake_at - time.monotonic())
                    if wait_s > 0:
                        time.sleep(wait_s)
                    continue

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
                    snapshot_hint=(
                        snapshot_hints.get(entry.url) if snapshot_hints else None
                    ),
                    stability_check=stability_check,
                    stability_delay=stability_delay,
                    max_bytes=max_bytes,
                    on_event=on_event,
                    run_start_perf=run_t0,
                )
                all_results.append(record)
                cached_delay = (
                    robots_cache.get_cached_crawl_delay(entry.url)
                    if respect_robots
                    else None
                )
                obs_delay = (
                    max(min_delay, cached_delay)
                    if cached_delay is not None
                    else None
                )
                mercator.mark_done(
                    host_key_for_url(entry.url),
                    now=time.monotonic(),
                    observed_delay=obs_delay,
                )

                if max_depth > 0 and record.depth < max_depth:
                    new_entries, next_id, admitted_count = admit_links_for_record(
                        record,
                        max_depth=max_depth,
                        next_id=next_id,
                        admitted_count=admitted_count,
                        max_pages=max_pages,
                        visited=visited,
                        seed_hosts=seed_hosts,
                        host_counts=host_counts,
                        same_domain=same_domain,
                        max_per_host=max_per_host,
                    )
                    if new_entries:
                        mercator.push_many(new_entries, now=time.monotonic())

                emit_event(
                    on_event,
                    "frontier_stats",
                    run_start_perf=run_t0,
                    depth=max((r.depth for r in all_results), default=0),
                    visited=len(visited),
                    queued=mercator.queued_count(),
                    in_flight=0,
                    completed=len(all_results),
                    host_stats=mercator.host_stats(),
                )

            all_results.sort(key=lambda r: (r.depth, r.id))
        else:
            for depth in range(max_depth + 1):
                if not frontier:
                    break
                frontier = _prioritize_level(frontier)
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
                        snapshot_hint=(
                            snapshot_hints.get(entry.url) if snapshot_hints else None
                        ),
                        stability_check=stability_check,
                        stability_delay=stability_delay,
                        max_bytes=max_bytes,
                        on_event=on_event,
                        run_start_perf=run_t0,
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

    elapsed = time.perf_counter() - run_t0
    metrics = compute_worker_metrics(all_results, elapsed, 1)
    emit_event(
        on_event,
        "run_finished",
        run_start_perf=run_t0,
        total=len(all_results),
        succeeded=sum(1 for r in all_results if not r.error),
        failed=sum(1 for r in all_results if r.error),
        elapsed_s=round(elapsed, 6),
        workers=1,
        utilization=metrics["utilization"],
        imbalance=metrics["imbalance"],
        per_worker_busy_s=metrics["per_worker_busy_s"],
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
    snapshot_dir: str | Path | None = None,
    changes_csv_path: str | Path | None = None,
    stability_check: bool = False,
    stability_delay: float = DEFAULT_STABILITY_DELAY,
    monitor_runs: int = 1,
    monitor_interval: float = 0.0,
    max_bytes: int = DEFAULT_MAX_BYTES,
    frontier_mode: str = DEFAULT_FRONTIER_MODE,
    per_host_concurrency: int = DEFAULT_PER_HOST_CONCURRENCY,
    priority_mode: str = DEFAULT_PRIORITY_MODE,
    focus_keywords: Sequence[str] | str | None = None,
    on_event: EventCallback | EventEmitter | None = None,
) -> list[CrawlResult]:
    """Load URLs from input_path, crawl sequentially (optionally BFS/monitored), and write outputs."""
    entries = load_urls(input_path)
    return run_monitored_crawl(
        entries,
        lambda hints: crawl_entries_sequential(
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
            snapshot_hints=hints,
            stability_check=stability_check,
            stability_delay=stability_delay,
            max_bytes=max_bytes,
            frontier_mode=frontier_mode,
            per_host_concurrency=per_host_concurrency,
            priority_mode=priority_mode,
            focus_keywords=focus_keywords,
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
        "--frontier",
        choices=list(FRONTIER_MODES),
        default=DEFAULT_FRONTIER_MODE,
        help=f"Frontier mode: level BFS barrier or Mercator streaming (default: {DEFAULT_FRONTIER_MODE}).",
    )
    parser.add_argument(
        "--per-host-concurrency",
        type=int,
        default=DEFAULT_PER_HOST_CONCURRENCY,
        help=f"Max concurrent requests per host in streaming frontier (default: {DEFAULT_PER_HOST_CONCURRENCY}).",
    )
    parser.add_argument(
        "--priority",
        choices=list(PRIORITY_MODES),
        default=DEFAULT_PRIORITY_MODE,
        help=f"Frontier priority ordering (default: {DEFAULT_PRIORITY_MODE}).",
    )
    parser.add_argument(
        "--focus-keywords",
        nargs="*",
        default=None,
        help="Optional keywords boosting URL priority when --priority score is active.",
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
        snapshot_dir=args.snapshot_dir,
        stability_check=args.stability_check,
        monitor_runs=args.monitor_runs,
        monitor_interval=args.monitor_interval,
        max_bytes=args.max_bytes,
        frontier_mode=args.frontier,
        per_host_concurrency=args.per_host_concurrency,
        priority_mode=args.priority,
        focus_keywords=args.focus_keywords,
    )
    elapsed = time.perf_counter() - start
    print(build_cli_summary(results, elapsed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
