"""Parallel and sequential web crawler package for CSC-440."""

from __future__ import annotations

from typing import Any

from crawler.common import (
    CSV_FIELDNAMES,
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
    ExtractedPageData,
    HostRateLimiter,
    RobotsPolicyCache,
    SnapshotHint,
    UrlEntry,
    build_next_bfs_frontier,
    compute_normalized_hash,
    compute_sha256,
    compute_worker_metrics,
    crawl_url,
    detect_dynamic_suspected,
    extract_embedded_state_text,
    extract_full_page_data,
    extract_page_info,
    is_binary_url,
    load_urls,
    normalize_url,
    prepare_bfs_state,
    validate_url,
    write_crawl_outputs,
    write_pages_jsonl,
    write_results_csv,
)

__all__ = [
    "CSV_FIELDNAMES",
    "CrawlResult",
    "DEFAULT_DELAY",
    "DEFAULT_DEPTH",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_PAGES",
    "DEFAULT_MAX_PER_HOST",
    "DEFAULT_RETRIES",
    "DEFAULT_SCHEDULE",
    "DEFAULT_STABILITY_DELAY",
    "DEFAULT_TIMEOUT",
    "DEFAULT_USER_AGENT",
    "ExtractedPageData",
    "HostRateLimiter",
    "RobotsPolicyCache",
    "SCHEDULE_STRATEGIES",
    "SnapshotHint",
    "UrlEntry",
    "build_next_bfs_frontier",
    "compute_normalized_hash",
    "compute_sha256",
    "compute_worker_metrics",
    "crawl_parallel",
    "crawl_sequential",
    "crawl_url",
    "detect_dynamic_suspected",
    "extract_embedded_state_text",
    "extract_full_page_data",
    "extract_page_info",
    "is_binary_url",
    "load_urls",
    "normalize_url",
    "prepare_bfs_state",
    "validate_url",
    "write_crawl_outputs",
    "write_pages_jsonl",
    "write_results_csv",
]


def __getattr__(name: str) -> Any:
    # Lazily expose runner functions so `python -m crawler.sequential` /
    # `python -m crawler.parallel` do not trigger runpy pre-import warnings.
    if name == "crawl_sequential":
        from crawler.sequential import crawl_sequential

        return crawl_sequential
    if name == "crawl_parallel":
        from crawler.parallel import crawl_parallel

        return crawl_parallel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
