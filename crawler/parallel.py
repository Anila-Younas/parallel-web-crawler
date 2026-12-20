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
import warnings
from concurrent.futures import FIRST_COMPLETED, Executor, Future, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any, Sequence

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
    DEFAULT_WORKER_LIMIT,
    SCHEDULE_STRATEGIES,
    CrawlResult,
    HostRateLimiter,
    RobotsPolicyCache,
    SnapshotHint,
    UrlEntry,
    admit_links_for_record,
    build_cli_summary,
    build_next_bfs_frontier,
    compute_worker_metrics,
    FetchedPage,
    ExtractedPageData,
    crawl_url,
    fetch_page,
    finish_fetched_page,
    load_urls,
    should_render_page,
    order_entries_for_largest_first,
    prepare_bfs_state,
    run_monitored_crawl,
    validate_worker_count,
    WorkerOversubscriptionWarning,
)
from crawler.autothrottle import (
    DEFAULT_MAX_DELAY,
    DEFAULT_TARGET_CONCURRENCY,
    AutoThrottleController,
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
from crawler.pipeline import (
    DEFAULT_PARSE_MODE,
    DEFAULT_PARSE_QUEUE_SIZE,
    PARSE_MODES,
    ParsePipeline,
)
from crawler.router import (
    DEFAULT_INLINE_MAX_BYTES,
    DEFAULT_SPLIT_MIN_BYTES,
    DEFAULT_SPLIT_MIN_CUTS,
    DEFAULT_STATIC_THRESHOLD_BYTES,
    ROUTER_MODES,
    RouterConfig,
)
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
    frontier_mode: str = DEFAULT_FRONTIER_MODE,
    per_host_concurrency: int = DEFAULT_PER_HOST_CONCURRENCY,
    priority_mode: str = DEFAULT_PRIORITY_MODE,
    focus_keywords: Sequence[str] | str | None = None,
    autothrottle: bool = False,
    target_concurrency: float = DEFAULT_TARGET_CONCURRENCY,
    max_delay: float = DEFAULT_MAX_DELAY,
    worker_limit: int = DEFAULT_WORKER_LIMIT,
    parse_mode: str = DEFAULT_PARSE_MODE,
    parse_workers: int | None = None,
    parse_queue_size: int = DEFAULT_PARSE_QUEUE_SIZE,
    split_min_bytes: int = 0,
    split_max_chunks: int | None = None,
    parse_pool: Executor | None = None,
    router: RouterConfig | None = None,
    run_stats: dict[str, Any] | None = None,
    on_event: EventCallback | EventEmitter | None = None,
) -> list[CrawlResult]:
    """Crawl URL entries concurrently using ThreadPoolExecutor and level-by-level BFS.

    ``parse_mode`` selects where HTML parsing runs (see crawler/pipeline.py):
    ``inline`` (in the fetcher thread, original behaviour), ``thread`` or
    ``process`` (a separate parse pool of ``parse_workers`` fed through a
    bounded queue of ``parse_queue_size`` fetched pages). ``run_stats``, if
    given, is filled with per-run stage statistics (pool start-up, sums).
    ``parse_pool`` is an optional pool from ``pipeline.start_parse_pool`` that the
    caller started before the crawl and shuts down after it ("warm" start).

    Workers never write to CSV/JSONL/HTML or mutate shared visited/frontier state.
    Only the main thread collects results, updates visited, builds the next BFS
    frontier in deterministic discovery order, and writes output files once.
    """
    oversubscription = validate_worker_count(max_workers, limit=worker_limit)
    if oversubscription is not None:
        warnings.warn(oversubscription, WorkerOversubscriptionWarning, stacklevel=2)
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
    if parse_mode not in PARSE_MODES:
        raise ValueError(f"Unsupported parse_mode {parse_mode!r}; expected {PARSE_MODES}")
    if parse_mode != "inline" and stability_check:
        raise ValueError(
            "--stability-check re-fetches and re-parses inside the fetch thread; "
            "use it with --parse-mode inline"
        )
    if parse_workers is None:
        parse_workers = max_workers
    if parse_mode != "inline":
        oversub = validate_worker_count(parse_workers, limit=worker_limit, name="parse_workers")
        if oversub is not None:
            warnings.warn(oversub, WorkerOversubscriptionWarning, stacklevel=2)
    if parse_queue_size < 1:
        raise ValueError("parse_queue_size must be >= 1")
    if parse_pool is not None and parse_mode == "inline":
        raise ValueError("parse_pool needs parse_mode thread or process")
    if router is not None and router.mode != "off" and parse_mode == "inline":
        raise ValueError("router needs parse_mode thread or process")
    if split_min_bytes < 0:
        raise ValueError("split_min_bytes must be >= 0")
    if split_min_bytes and parse_mode == "inline":
        raise ValueError("--split-min-bytes needs --parse-mode thread or process (fragments run in the parse pool)")
    if split_max_chunks is not None and split_max_chunks < 2:
        raise ValueError("split_max_chunks must be >= 2")
    if not entries:
        return []

    robots_cache = RobotsPolicyCache(user_agent=user_agent)
    rate_limiter = HostRateLimiter()
    throttle_ctrl = AutoThrottleController(
        enabled=autothrottle,
        min_delay=min_delay,
        max_delay=max_delay,
        target_concurrency=target_concurrency,
    )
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
        frontier_mode=frontier_mode,
        priority_mode=priority_mode,
        per_host_concurrency=per_host_concurrency,
        autothrottle=autothrottle,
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
            autothrottle=throttle_ctrl,
            on_event=on_event,
            run_start_perf=run_t0,
        )

    def _worker_chunk(chunk: Sequence[tuple[int, UrlEntry]]) -> list[tuple[int, CrawlResult]]:
        return [(idx, _worker(entry)) for idx, entry in chunk]

    # --- pipeline stage functions (parse_mode thread/process) -------------------
    def _fetch(entry: UrlEntry) -> CrawlResult | FetchedPage:
        return fetch_page(
            entry,
            session=_get_thread_session(),
            timeout=timeout,
            min_delay=min_delay,
            max_retries=max_retries,
            respect_robots=respect_robots,
            robots_cache=robots_cache,
            rate_limiter=rate_limiter,
            user_agent=user_agent,
            snapshot_hint=(snapshot_hints.get(entry.url) if snapshot_hints else None),
            stability_check=False,
            max_bytes=max_bytes,
            autothrottle=throttle_ctrl,
            on_event=on_event,
            run_start_perf=run_t0,
        )

    def _finish(
        fetched: FetchedPage, extracted: ExtractedPageData, parse_ms: float, **stage: Any
    ) -> CrawlResult:
        return finish_fetched_page(
            fetched,
            extracted,
            parse_ms,
            save_html=save_html,
            render_mode=render_mode,
            render_manager=render_manager,
            timeout=timeout,
            user_agent=user_agent,
            max_bytes=max_bytes,
            on_event=on_event,
            run_start_perf=run_t0,
            **stage,
        )

    def _resolve(item: CrawlResult | Future) -> CrawlResult:
        return item.result() if isinstance(item, Future) else item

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

    pipeline: ParsePipeline | None = None
    try:
        if parse_mode == "inline":
            stage_cm: Any = ThreadPoolExecutor(max_workers=max_workers)
        else:
            pipeline = ParsePipeline(
                fetch_workers=max_workers,
                parse_mode=parse_mode,
                parse_workers=parse_workers,
                queue_size=parse_queue_size,
                fetch_fn=_fetch,
                finish_fn=_finish,
                needs_followup=lambda ex: should_render_page(ex, render_mode),
                on_event=on_event,
                run_start_perf=run_t0,
                split_min_bytes=split_min_bytes,
                split_max_chunks=split_max_chunks,
                parse_pool=parse_pool,
                router=router,
            )
            stage_cm = pipeline
        with stage_cm as executor:
            if pipeline is None:
                def submit_entry(entry: UrlEntry) -> Future:
                    return executor.submit(_worker, entry)

                def submit_chunk(chunk: Sequence[tuple[int, UrlEntry]]) -> Future:
                    return executor.submit(_worker_chunk, chunk)
            else:
                submit_entry = pipeline.submit
                submit_chunk = pipeline.submit_chunk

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
                target_in_flight = max(1, 2 * max_workers)
                pending_futures: dict[object, tuple[UrlEntry, str]] = {}

                while True:
                    while len(pending_futures) < target_in_flight:
                        next_entry = mercator.pop_ready(time.monotonic())
                        if next_entry is None:
                            break
                        fut = submit_entry(next_entry)
                        pending_futures[fut] = (
                            next_entry,
                            host_key_for_url(next_entry.url),
                        )

                    if not pending_futures:
                        if mercator.is_exhausted():
                            break
                        wake_at = mercator.next_ready_time()
                        if wake_at is not None:
                            wait_s = max(0.0, wake_at - time.monotonic())
                            if wait_s > 0:
                                time.sleep(wait_s)
                        continue

                    next_wake = (
                        mercator.next_ready_time() if mercator.has_queued() else None
                    )
                    timeout_wait = (
                        max(0.0, next_wake - time.monotonic())
                        if next_wake is not None
                        else None
                    )
                    done, _ = wait(
                        pending_futures.keys(),
                        timeout=timeout_wait,
                        return_when=FIRST_COMPLETED,
                    )
                    for fut in done:
                        finished_entry, host_key = pending_futures.pop(fut)
                        record = fut.result()
                        all_results.append(record)

                        cached_delay = (
                            robots_cache.get_cached_crawl_delay(finished_entry.url)
                            if respect_robots
                            else None
                        )
                        obs_delay, _, blocked_until = throttle_ctrl.current_delay(
                            finished_entry.url,
                            crawl_delay=cached_delay,
                        )
                        if blocked_until > 0.0:
                            mercator.set_host_next_allowed(host_key, blocked_until)
                        mercator.mark_done(
                            host_key,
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
                        in_flight=len(pending_futures),
                        completed=len(all_results),
                        host_stats=mercator.host_stats(),
                        **(pipeline.stats() if pipeline is not None else {}),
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
                    ordered_level: list[CrawlResult | None] = [None] * len(frontier)

                    if schedule == "static-chunks":
                        num_chunks = min(max_workers, len(frontier))
                        indexed = list(enumerate(frontier))
                        chunks = [indexed[i::num_chunks] for i in range(num_chunks)]
                        chunk_futures = [submit_chunk(ch) for ch in chunks]
                        for future in as_completed(chunk_futures):
                            for idx, record in future.result():
                                ordered_level[idx] = _resolve(record)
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
                            submit_entry(entry): orig_idx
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
    stage_stats: dict[str, Any] = {
        "parse_mode": parse_mode,
        "parse_workers": parse_workers if parse_mode != "inline" else max_workers,
        "parse_queue_size": parse_queue_size if parse_mode != "inline" else 0,
        "pool_startup_ms": round(pipeline.pool_startup_ms, 3) if pipeline else 0.0,
        "pool_prestarted": pipeline.pool_prestarted if pipeline else False,
        "route_counts": pipeline.stats()["route_counts"] if pipeline else {},
        "put_blocked_ms": pipeline.stats()["put_blocked_ms"] if pipeline else 0.0,
        "max_queue_depth": pipeline.stats()["max_queue_depth"] if pipeline else 0,
        "fallback_parsed": pipeline.stats()["fallback_parsed"] if pipeline else 0,
        "pool_broken": pipeline.stats()["pool_broken"] if pipeline else None,
        "split_pages": pipeline.stats()["split_pages"] if pipeline else 0,
        "split_chunks": pipeline.stats()["split_chunks"] if pipeline else 0,
        "sum_queue_wait_ms": round(sum(r.queue_wait_ms for r in all_results), 3),
        "sum_ipc_ms": round(sum(r.ipc_ms for r in all_results), 3),
        "sum_fetch_ms": round(sum(r.fetch_ms for r in all_results), 3),
        "sum_parse_ms": round(sum(r.parse_ms for r in all_results), 3),
    }
    if run_stats is not None:
        run_stats.update(stage_stats)
        run_stats["utilization"] = metrics["utilization"]
        run_stats["imbalance"] = metrics["imbalance"]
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
        **stage_stats,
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
    frontier_mode: str = DEFAULT_FRONTIER_MODE,
    per_host_concurrency: int = DEFAULT_PER_HOST_CONCURRENCY,
    priority_mode: str = DEFAULT_PRIORITY_MODE,
    focus_keywords: Sequence[str] | str | None = None,
    autothrottle: bool = False,
    target_concurrency: float = DEFAULT_TARGET_CONCURRENCY,
    max_delay: float = DEFAULT_MAX_DELAY,
    worker_limit: int = DEFAULT_WORKER_LIMIT,
    parse_mode: str = DEFAULT_PARSE_MODE,
    parse_workers: int | None = None,
    parse_queue_size: int = DEFAULT_PARSE_QUEUE_SIZE,
    split_min_bytes: int = 0,
    split_max_chunks: int | None = None,
    router: RouterConfig | None = None,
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
            frontier_mode=frontier_mode,
            per_host_concurrency=per_host_concurrency,
            priority_mode=priority_mode,
            focus_keywords=focus_keywords,
            autothrottle=autothrottle,
            target_concurrency=target_concurrency,
            max_delay=max_delay,
            worker_limit=worker_limit,
            parse_mode=parse_mode,
            parse_workers=parse_workers,
            parse_queue_size=parse_queue_size,
            split_min_bytes=split_min_bytes,
            split_max_chunks=split_max_chunks,
            router=router,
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
        "-w",
        "--workers",
        type=int,
        default=4,
        help=(
            "Number of ThreadPoolExecutor worker threads, 1..--worker-limit "
            "(default: 4). A warning is printed when above os.cpu_count()."
        ),
    )
    parser.add_argument(
        "--parse-mode",
        choices=list(PARSE_MODES),
        default=DEFAULT_PARSE_MODE,
        help=(
            "Where HTML parsing runs: inline in the fetch thread (default), a "
            "separate thread pool, or a warm process pool fed by a bounded queue."
        ),
    )
    parser.add_argument(
        "--parse-workers",
        type=int,
        default=None,
        help="Parse pool size for --parse-mode thread|process (default: = --workers).",
    )
    parser.add_argument(
        "--parse-queue-size",
        type=int,
        default=DEFAULT_PARSE_QUEUE_SIZE,
        help=f"Bounded fetched-page queue between fetch and parse stages (default: {DEFAULT_PARSE_QUEUE_SIZE}).",
    )
    parser.add_argument(
        "--split-min-bytes",
        type=int,
        default=0,
        help="Split pages of at least this many bytes into fragments parsed in parallel "
        "(intra-page divide and conquer; needs --parse-mode thread|process; 0 = off, default).",
    )
    parser.add_argument(
        "--route",
        choices=list(ROUTER_MODES),
        default="off",
        help="Per-page parse route (needs --parse-mode thread|process): off (default), static "
        "(pages >= --route-static-bytes to the pool, rest inline) or adaptive (size, safe cut "
        "points, content type, JS heuristic; see crawler/router.py).",
    )
    parser.add_argument("--route-inline-max-bytes", type=int, default=DEFAULT_INLINE_MAX_BYTES,
                        help="adaptive: parse pages up to this size inline (default: %(default)s).")
    parser.add_argument("--route-split-min-bytes", type=int, default=DEFAULT_SPLIT_MIN_BYTES,
                        help="adaptive: try to split pages of at least this size (default: %(default)s).")
    parser.add_argument("--route-split-min-cuts", type=int, default=DEFAULT_SPLIT_MIN_CUTS,
                        help="adaptive: minimum safe cut points to split (default: %(default)s).")
    parser.add_argument("--route-static-bytes", type=int, default=DEFAULT_STATIC_THRESHOLD_BYTES,
                        help="static: size threshold for the pool (default: %(default)s).")
    parser.add_argument(
        "--split-max-chunks",
        type=int,
        default=None,
        help="Maximum fragments per split page (default: --parse-workers).",
    )
    parser.add_argument(
        "--worker-limit",
        type=int,
        default=DEFAULT_WORKER_LIMIT,
        help=(
            f"Upper bound accepted for --workers, at most {DEFAULT_WORKER_LIMIT} "
            f"(default: {DEFAULT_WORKER_LIMIT})."
        ),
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
        "--min-delay",
        dest="delay",
        type=float,
        default=DEFAULT_DELAY,
        help=f"Minimum polite delay per host in seconds (default: {DEFAULT_DELAY}).",
    )
    parser.add_argument(
        "--autothrottle",
        action="store_true",
        help="Adapt per-host delays dynamically from latency, errors, and Retry-After.",
    )
    parser.add_argument(
        "--target-concurrency",
        type=float,
        default=DEFAULT_TARGET_CONCURRENCY,
        help=f"Target concurrency divisor for AutoThrottle latency scaling (default: {DEFAULT_TARGET_CONCURRENCY}).",
    )
    parser.add_argument(
        "--max-delay",
        type=float,
        default=DEFAULT_MAX_DELAY,
        help=f"Maximum per-host AutoThrottle delay ceiling in seconds (default: {DEFAULT_MAX_DELAY}).",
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
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        oversubscription = validate_worker_count(
            args.workers, limit=args.worker_limit, name="--workers"
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.split_min_bytes < 0:
        parser.error("--split-min-bytes must be >= 0")
    if args.route != "off" and args.parse_mode == "inline":
        parser.error("--route needs --parse-mode thread or process")
    try:
        args.router = RouterConfig(
            mode=args.route,
            inline_max_bytes=args.route_inline_max_bytes,
            split_min_bytes=args.route_split_min_bytes,
            split_min_cuts=args.route_split_min_cuts,
            static_threshold_bytes=args.route_static_bytes,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.split_min_bytes and args.parse_mode == "inline":
        parser.error("--split-min-bytes needs --parse-mode thread or process")
    if args.split_max_chunks is not None and args.split_max_chunks < 2:
        parser.error("--split-max-chunks must be >= 2")
    if oversubscription is not None:
        print(f"WARNING: {oversubscription}", file=sys.stderr)
    start = time.perf_counter()
    with warnings.catch_warnings():
        # Already reported once on stderr above; do not repeat per monitor run.
        warnings.simplefilter("ignore", WorkerOversubscriptionWarning)
        results = _run_cli_crawl(args)
    elapsed = time.perf_counter() - start
    metrics = compute_worker_metrics(results, elapsed, args.workers)
    print(build_cli_summary(results, elapsed))
    print(
        f"Worker metrics ({args.schedule}, p={args.workers}): "
        f"utilization={metrics['utilization']:.1%}, imbalance={metrics['imbalance']:.2f}x"
    )
    return 0


def _run_cli_crawl(args: argparse.Namespace) -> list[CrawlResult]:
    return crawl_parallel(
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
        frontier_mode=args.frontier,
        per_host_concurrency=args.per_host_concurrency,
        priority_mode=args.priority,
        focus_keywords=args.focus_keywords,
        autothrottle=args.autothrottle,
        target_concurrency=args.target_concurrency,
        max_delay=args.max_delay,
        worker_limit=args.worker_limit,
        parse_mode=args.parse_mode,
        parse_workers=args.parse_workers,
        parse_queue_size=args.parse_queue_size,
        split_min_bytes=args.split_min_bytes,
        split_max_chunks=args.split_max_chunks,
        router=args.router,
    )


if __name__ == "__main__":
    sys.exit(main())
