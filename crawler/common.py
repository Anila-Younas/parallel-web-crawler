"""Shared crawling, HTML extraction, politeness, and CSV/JSONL utilities.

Architectural notes:
- Worker-isolation & single-writer output: workers return one immutable
  CrawlResult record each and never mutate shared output lists or open CSV,
  JSONL, or HTML files. Only the main thread collects results and writes files.
- Thread-local requests.Session usage avoids sharing mutable Session state
  (cookies/adapters) across ThreadPoolExecutor worker threads, improving on the
  shared Session pattern observed in references/erikvanzijst-gist/mt.py.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import statistics
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import requests

# Must run before bs4 is imported (bs4 imports lxml eagerly); see parser_backend.
from crawler.parser_backend import select_parser

_SELECTED_PARSER = select_parser()

from bs4 import BeautifulSoup  # noqa: E402

from crawler.autothrottle import AutoThrottleController, parse_retry_after
from crawler.events import EventCallback, EventEmitter, emit_event
from crawler.render import (
    DEFAULT_RENDER_MODE,
    DEFAULT_RENDER_WORKERS,
    RENDER_MODES,
    RenderManager,
)
from crawler.snapshots import (
    SnapshotHint,
    compute_normalized_hash,
    evaluate_and_update_snapshots,
    load_snapshot_hints,
)

CSV_FIELDNAMES: tuple[str, ...] = (
    "id",
    "url",
    "title",
    "status",
    "link_count",
    "fetch_duration",
    "error",
    "final_url",
    "content_type",
    "meta_description",
    "canonical_url",
    "html_lang",
    "h1_count",
    "h2_count",
    "h3_count",
    "word_count",
    "image_count",
    "page_size_bytes",
    "truncated",
    "content_hash",
    "page_type",
    "fetch_ms",
    "parse_ms",
    "worker",
    "crawled_at",
    "depth",
    "parent_url",
    "etag",
    "last_modified",
    "change_status",
    "volatile",
    "route",  # parse route chosen by the router (crawler/router.py); empty when not routed
)

DEFAULT_TIMEOUT: float = 10.0
DEFAULT_DELAY: float = 0.1
DEFAULT_RETRIES: int = 0
DEFAULT_DEPTH: int = 0
DEFAULT_MAX_PAGES: int = 200
DEFAULT_MAX_PER_HOST: int = 50
DEFAULT_STABILITY_DELAY: float = 1.0
DEFAULT_MAX_BYTES: int = 2 * 1024 * 1024  # 2 MiB
DEFAULT_SCHEDULE: str = "dynamic"
SCHEDULE_STRATEGIES: tuple[str, ...] = ("static-chunks", "dynamic", "largest-first")
DEFAULT_USER_AGENT: str = "CSC440ParallelCrawler/1.0"
HTML_CONTENT_TYPES: frozenset[str] = frozenset({"text/html", "application/xhtml+xml"})
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".7z",
        ".avi",
        ".bin",
        ".bmp",
        ".bz2",
        ".css",
        ".csv",
        ".dmg",
        ".doc",
        ".docx",
        ".eot",
        ".exe",
        ".gif",
        ".gz",
        ".ico",
        ".iso",
        ".jpeg",
        ".jpg",
        ".js",
        ".json",
        ".mov",
        ".mp3",
        ".mp4",
        ".msi",
        ".otf",
        ".pdf",
        ".png",
        ".ppt",
        ".pptx",
        ".rar",
        ".svg",
        ".tar",
        ".tgz",
        ".ttf",
        ".wav",
        ".webm",
        ".webp",
        ".woff",
        ".woff2",
        ".xls",
        ".xlsx",
        ".xml",
        ".xz",
        ".zip",
    }
)
BS4_PARSER: str = _SELECTED_PARSER

# Upper bound for any configurable worker limit. Threads in this crawler are
# I/O-bound, so p > os.cpu_count() is legal, but it is flagged because CPU-side
# stages (parsing) cannot speed up past the core count and the benchmark
# matrix (p = 1..12 on a 12-logical-core machine) should stay interpretable.
ABSOLUTE_MAX_WORKERS: int = 64
DEFAULT_WORKER_LIMIT: int = ABSOLUTE_MAX_WORKERS


class WorkerOversubscriptionWarning(UserWarning):
    """Requested worker count exceeds os.cpu_count() (logical CPUs)."""


def validate_worker_count(
    workers: int,
    *,
    limit: int = DEFAULT_WORKER_LIMIT,
    name: str = "max_workers",
) -> str | None:
    """Validate ``1 <= workers <= limit <= ABSOLUTE_MAX_WORKERS``.

    Raises ValueError on an invalid count or limit. Returns a human-readable
    oversubscription message when ``workers > os.cpu_count()``, else None.
    The caller decides how to surface that message (warnings.warn / stderr).
    """
    if limit < 1 or limit > ABSOLUTE_MAX_WORKERS:
        raise ValueError(
            f"worker limit must be between 1 and {ABSOLUTE_MAX_WORKERS}, got {limit}"
        )
    if workers < 1:
        raise ValueError(f"{name} must be at least 1")
    if workers > limit:
        raise ValueError(f"{name}={workers} exceeds the configured limit {limit}")
    cpus = os.cpu_count() or 1
    if workers > cpus:
        return (
            f"{name}={workers} exceeds os.cpu_count()={cpus}; threads will "
            f"oversubscribe the logical CPUs (acceptable for I/O waits, but "
            f"CPU-bound stages cannot speed up beyond {cpus})."
        )
    return None


def _proxies_for_url(url: str) -> dict[str, str] | None:
    """Bypass environment HTTP(S)_PROXY for loopback hosts."""
    hostname = (urlsplit(url).hostname or "").lower()
    if hostname in LOOPBACK_HOSTS:
        return {"no_proxy": "127.0.0.1,localhost,::1"}
    return None


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _normalize_whitespace(value: str) -> str:
    """Collapse internal whitespace and strip surrounding spaces."""
    return " ".join(value.split())


def compute_sha256(text: str) -> str:
    """Return SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class UrlEntry:
    """Validated/queued input URL paired with its stable 1-based input ID."""

    id: int
    url: str
    depth: int = 0
    parent_url: str = ""


@dataclass(frozen=True, slots=True)
class ExtractedPageData:
    """Structured content extracted from an HTML document."""

    title: str = ""
    meta_description: str = ""
    canonical_url: str = ""
    html_lang: str = ""
    h1: tuple[str, ...] = ()
    h2: tuple[str, ...] = ()
    h3: tuple[str, ...] = ()
    text: str = ""
    word_count: int = 0
    link_count: int = 0
    links: tuple[dict[str, Any], ...] = ()
    images: tuple[dict[str, str], ...] = ()
    content_hash: str = ""
    page_type: str = "static"
    has_embedded_state: bool = False


@dataclass(frozen=True, slots=True)
class CrawlResult:
    """Immutable result record returned by a single-URL crawl."""

    id: int
    url: str
    title: str
    status: int | str
    link_count: int
    fetch_duration: float
    error: str
    final_url: str = ""
    content_type: str = ""
    meta_description: str = ""
    canonical_url: str = ""
    html_lang: str = ""
    h1: tuple[str, ...] = ()
    h2: tuple[str, ...] = ()
    h3: tuple[str, ...] = ()
    text: str = ""
    word_count: int = 0
    links: tuple[dict[str, Any], ...] = ()
    images: tuple[dict[str, str], ...] = ()
    page_size_bytes: int = 0
    truncated: bool = False
    content_hash: str = ""
    page_type: str = ""
    fetch_ms: float = 0.0
    parse_ms: float = 0.0
    worker: str = ""
    crawled_at: str = field(default_factory=_utc_now_iso)
    depth: int = 0
    parent_url: str = ""
    etag: str = ""
    last_modified: str = ""
    change_status: str = ""
    volatile: bool = False
    raw_html: str | None = None
    # Pipeline stage timings (parse-mode thread/process only). Kept out of
    # results.csv / pages.jsonl so the established output formats are unchanged.
    queue_wait_ms: float = 0.0
    ipc_ms: float = 0.0
    parse_worker: str = ""
    # Parse route (inline/pool/split/render); the only stage field in results.csv,
    # appended as the last column so existing columns keep their positions.
    route: str = ""

    def to_csv_row(self) -> dict[str, object]:
        """Serialize scalar fields into a dict matching CSV_FIELDNAMES."""
        return {
            "id": self.id,
            "url": self.url,
            "title": self.title,
            "status": "" if self.status == "" or self.status is None else self.status,
            "link_count": self.link_count,
            "fetch_duration": f"{self.fetch_duration:.6f}",
            "error": self.error,
            "final_url": self.final_url,
            "content_type": self.content_type,
            "meta_description": self.meta_description,
            "canonical_url": self.canonical_url,
            "html_lang": self.html_lang,
            "h1_count": len(self.h1),
            "h2_count": len(self.h2),
            "h3_count": len(self.h3),
            "word_count": self.word_count,
            "image_count": len(self.images),
            "page_size_bytes": self.page_size_bytes,
            "truncated": self.truncated,
            "content_hash": self.content_hash,
            "page_type": self.page_type,
            "fetch_ms": f"{self.fetch_ms:.3f}",
            "parse_ms": f"{self.parse_ms:.3f}",
            "worker": self.worker,
            "crawled_at": self.crawled_at,
            "depth": self.depth,
            "parent_url": self.parent_url,
            "etag": self.etag,
            "last_modified": self.last_modified,
            "change_status": self.change_status,
            "volatile": self.volatile,
            "route": self.route,
        }

    def to_jsonl_dict(self) -> dict[str, object]:
        """Serialize the full extracted page record (excluding raw HTML blob)."""
        return {
            "id": self.id,
            "url": self.url,
            "final_url": self.final_url,
            "status": "" if self.status == "" or self.status is None else self.status,
            "content_type": self.content_type,
            "title": self.title,
            "meta_description": self.meta_description,
            "canonical_url": self.canonical_url,
            "html_lang": self.html_lang,
            "h1": list(self.h1),
            "h2": list(self.h2),
            "h3": list(self.h3),
            "text": self.text,
            "word_count": self.word_count,
            "link_count": self.link_count,
            "links": list(self.links),
            "images": list(self.images),
            "page_size_bytes": self.page_size_bytes,
            "truncated": self.truncated,
            "content_hash": self.content_hash,
            "page_type": self.page_type,
            "fetch_duration": round(self.fetch_duration, 6),
            "fetch_ms": round(self.fetch_ms, 3),
            "parse_ms": round(self.parse_ms, 3),
            "worker": self.worker,
            "crawled_at": self.crawled_at,
            "depth": self.depth,
            "parent_url": self.parent_url,
            "etag": self.etag,
            "last_modified": self.last_modified,
            "change_status": self.change_status,
            "volatile": self.volatile,
            "error": self.error,
        }


def validate_url(url: str) -> tuple[bool, str]:
    """Validate that a URL is a well-formed HTTP or HTTPS URL.

    Returns:
        (True, "") if valid, otherwise (False, error_message).
    """
    if not url:
        return False, "Invalid URL: empty URL"
    if any(ch.isspace() for ch in url):
        return False, "Invalid URL: contains whitespace"

    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        return False, f"Invalid URL: {exc}"

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return False, f"Invalid URL: unsupported scheme '{parsed.scheme or 'none'}'"

    if not parsed.netloc or not parsed.hostname:
        return False, "Invalid URL: missing host"

    try:
        _ = parsed.port
    except ValueError as exc:
        return False, f"Invalid URL: {exc}"

    return True, ""


def normalize_url(url: str) -> str | None:
    """Normalize an HTTP/HTTPS URL (strip #fragment, lowercase scheme/host).

    Returns None if the URL is not a valid HTTP/HTTPS URL.
    """
    raw = url.strip()
    is_valid, _ = validate_url(raw)
    if not is_valid:
        return None

    parsed = urlsplit(raw)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = parsed.port
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        netloc = host
    elif port is not None:
        netloc = f"{host}:{port}"
    else:
        netloc = host

    path = parsed.path or "/"
    return urlunsplit((scheme, netloc, path, parsed.query, ""))


def is_binary_url(url: str) -> bool:
    """Return True if the URL path ends with a common binary/asset extension."""
    path = urlsplit(url).path.lower()
    dot_idx = path.rfind(".")
    slash_idx = path.rfind("/")
    if dot_idx == -1 or dot_idx < slash_idx:
        return False
    return path[dot_idx:] in BINARY_EXTENSIONS


def prepare_bfs_state(
    entries: Sequence[UrlEntry],
    *,
    max_pages: int,
    max_per_host: int,
) -> tuple[list[UrlEntry], set[str], set[str], dict[str, int]]:
    """Initialize main-thread-only BFS frontier, visited set, seed hosts, and host counts."""
    seed_frontier: list[UrlEntry] = []
    visited: set[str] = set()
    seed_hosts: set[str] = set()
    host_counts: dict[str, int] = {}

    for entry in entries:
        if len(seed_frontier) >= max_pages:
            break
        norm = normalize_url(entry.url)
        if norm is not None:
            if norm in visited:
                continue
            host = urlsplit(norm).netloc.lower()
            if host_counts.get(host, 0) >= max_per_host:
                continue
            visited.add(norm)
            seed_hosts.add(host)
            host_counts[host] = host_counts.get(host, 0) + 1
        seed_frontier.append(
            UrlEntry(
                id=len(seed_frontier) + 1,
                url=entry.url,
                depth=0,
                parent_url="",
            )
        )

    return seed_frontier, visited, seed_hosts, host_counts


def build_next_bfs_frontier(
    level_results: Sequence[CrawlResult],
    *,
    next_depth: int,
    next_id_start: int,
    visited: set[str],
    seed_hosts: set[str],
    host_counts: dict[str, int],
    max_pages: int,
    same_domain: bool,
    max_per_host: int,
) -> list[UrlEntry]:
    """Build the next deterministic BFS level on the main thread."""
    next_frontier: list[UrlEntry] = []

    for record in level_results:
        # Also record final redirected URL in visited so we do not re-crawl it.
        if record.final_url:
            norm_final = normalize_url(record.final_url)
            if norm_final is not None:
                visited.add(norm_final)

        if next_id_start + len(next_frontier) - 1 >= max_pages:
            break

        parent = record.final_url or record.url
        for link in record.links:
            if next_id_start + len(next_frontier) - 1 >= max_pages:
                break
            raw_target = link.get("url")
            if not isinstance(raw_target, str):
                continue
            norm = normalize_url(raw_target)
            if norm is None or is_binary_url(norm):
                continue
            if norm in visited:
                continue

            host = urlsplit(norm).netloc.lower()
            if same_domain and host not in seed_hosts:
                continue
            if host_counts.get(host, 0) >= max_per_host:
                continue

            visited.add(norm)
            host_counts[host] = host_counts.get(host, 0) + 1
            next_frontier.append(
                UrlEntry(
                    id=next_id_start + len(next_frontier),
                    url=norm,
                    depth=next_depth,
                    parent_url=parent,
                )
            )

    return next_frontier


def admit_links_for_record(
    record: CrawlResult,
    *,
    max_depth: int,
    next_id: int,
    admitted_count: int,
    max_pages: int,
    visited: set[str],
    seed_hosts: set[str],
    host_counts: dict[str, int],
    same_domain: bool,
    max_per_host: int,
) -> tuple[list[UrlEntry], int, int]:
    """Admit discovered links from a single CrawlResult onto the main-thread frontier."""
    if record.final_url:
        norm_final = normalize_url(record.final_url)
        if norm_final is not None:
            visited.add(norm_final)

    if record.depth >= max_depth or admitted_count >= max_pages:
        return [], next_id, admitted_count

    admitted: list[UrlEntry] = []
    parent = record.final_url or record.url
    next_depth = record.depth + 1
    for link in record.links:
        if admitted_count >= max_pages:
            break
        raw_target = link.get("url")
        if not isinstance(raw_target, str):
            continue
        norm = normalize_url(raw_target)
        if norm is None or is_binary_url(norm):
            continue
        if norm in visited:
            continue

        host = urlsplit(norm).netloc.lower()
        if same_domain and host not in seed_hosts:
            continue
        if host_counts.get(host, 0) >= max_per_host:
            continue

        visited.add(norm)
        host_counts[host] = host_counts.get(host, 0) + 1
        admitted.append(
            UrlEntry(
                id=next_id,
                url=norm,
                depth=next_depth,
                parent_url=parent,
            )
        )
        next_id += 1
        admitted_count += 1

    return admitted, next_id, admitted_count


def load_urls(file_path: str | Path) -> list[UrlEntry]:
    """Load unique non-empty URLs from a text file and assign stable IDs.

    Empty lines are discarded and duplicate lines are removed while preserving
    the order of first appearance. Invalid non-empty URLs are retained with
    their input ID so crawling produces an error row rather than aborting.
    """
    path = Path(file_path)
    seen: set[str] = set()
    entries: list[UrlEntry] = []

    # utf-8-sig strips a leading BOM, which Windows PowerShell 5.1
    # (Set-Content/Out-File -Encoding utf8) and Notepad write by default;
    # otherwise U+FEFF would become part of the first URL.
    with path.open("r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            url = raw_line.strip()
            if not url or url in seen:
                continue
            seen.add(url)
            entries.append(UrlEntry(id=len(entries) + 1, url=url, depth=0, parent_url=""))

    return entries


class RobotsPolicyCache:
    """Thread-safe per-origin cache for robots.txt rules."""

    def __init__(self, user_agent: str = DEFAULT_USER_AGENT) -> None:
        self.user_agent = user_agent
        self._master_lock = threading.Lock()
        self._origin_locks: dict[str, threading.Lock] = {}
        self._parsers: dict[str, RobotFileParser] = {}

    def _get_origin_lock(self, origin: str) -> threading.Lock:
        with self._master_lock:
            lock = self._origin_locks.get(origin)
            if lock is None:
                lock = threading.Lock()
                self._origin_locks[origin] = lock
            return lock

    def _get_parser(
        self,
        origin: str,
        session: requests.Session,
        timeout: float,
    ) -> RobotFileParser:
        with self._master_lock:
            cached = self._parsers.get(origin)
        if cached is not None:
            return cached

        origin_lock = self._get_origin_lock(origin)
        with origin_lock:
            with self._master_lock:
                cached = self._parsers.get(origin)
            if cached is not None:
                return cached

            parser = RobotFileParser()
            robots_url = f"{origin}/robots.txt"
            parser.set_url(robots_url)

            try:
                response = session.get(
                    robots_url,
                    timeout=timeout,
                    headers={"User-Agent": self.user_agent},
                    proxies=_proxies_for_url(robots_url),
                )
                if response.status_code == 200:
                    parser.parse(response.text.splitlines())
                elif response.status_code in {401, 403}:
                    parser.disallow_all = True
                else:
                    parser.allow_all = True
            except requests.RequestException:
                # If robots.txt cannot be reached, fall through to the actual
                # page fetch so the page request reports the true network error.
                parser.allow_all = True

            with self._master_lock:
                self._parsers[origin] = parser
            return parser

    def check_url(
        self,
        url: str,
        session: requests.Session,
        timeout: float,
    ) -> tuple[bool, float | None]:
        """Return (is_allowed, crawl_delay_seconds) for the target URL."""
        parsed = urlsplit(url)
        origin = f"{parsed.scheme.lower()}://{parsed.netloc}"
        parser = self._get_parser(origin, session, timeout)
        allowed = parser.can_fetch(self.user_agent, url)
        delay = parser.crawl_delay(self.user_agent)
        crawl_delay = float(delay) if delay is not None else None
        return allowed, crawl_delay

    def get_cached_crawl_delay(self, url: str) -> float | None:
        """Return cached robots.txt crawl-delay for ``url`` without performing network I/O."""
        try:
            parsed = urlsplit(url)
        except ValueError:
            return None
        origin = f"{parsed.scheme.lower()}://{parsed.netloc}"
        with self._master_lock:
            parser = self._parsers.get(origin)
        if parser is None:
            return None
        delay = parser.crawl_delay(self.user_agent)
        return float(delay) if delay is not None else None


class HostRateLimiter:
    """Thread-safe per-host polite rate limiter.

    Reserves future dispatch slots under a brief lock and sleeps outside the
    lock so requests targeting different hosts run fully concurrently.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_allowed: dict[str, float] = {}

    def wait_for_host(
        self,
        host_key: str,
        min_delay: float,
        *,
        on_event: EventCallback | EventEmitter | None = None,
        run_start_perf: float | None = None,
        reason: str = "polite",
        min_not_before: float = 0.0,
    ) -> float:
        """Sleep if needed to maintain at least min_delay between requests to host_key."""
        if min_delay <= 0 and min_not_before <= 0.0:
            return 0.0

        with self._lock:
            now = time.monotonic()
            scheduled = self._next_allowed.get(host_key, now)
            dispatch_at = max(now, scheduled, min_not_before)
            self._next_allowed[host_key] = dispatch_at + min_delay

        sleep_duration = dispatch_at - time.monotonic()
        if sleep_duration > 0:
            emit_event(
                on_event,
                "host_delay",
                run_start_perf=run_start_perf,
                host=host_key,
                delay_s=round(sleep_duration, 6),
                reason=reason,
            )
            time.sleep(sleep_duration)
            return sleep_duration
        return 0.0


_INITIAL_STATE_RE = re.compile(
    r"window\.__INITIAL_STATE__\s*=\s*", re.IGNORECASE
)
_APP_ROOT_IDS: frozenset[str] = frozenset({"root", "app", "__next", "__nuxt"})
_SKIP_EMBEDDED_KEYS: frozenset[str] = frozenset(
    {"__typename", "buildid", "assetprefix", "nonce", "csrftoken"}
)


def _collect_json_strings(node: Any, out: list[str]) -> None:
    """Recursively collect meaningful human-readable strings from JSON state."""
    if isinstance(node, str):
        cleaned = _normalize_whitespace(node)
        if cleaned and not cleaned.startswith(("http://", "https://", "/")):
            out.append(cleaned)
    elif isinstance(node, list):
        for item in node:
            _collect_json_strings(item, out)
    elif isinstance(node, dict):
        for key, val in node.items():
            if isinstance(key, str) and key.lower() in _SKIP_EMBEDDED_KEYS:
                continue
            _collect_json_strings(val, out)


def extract_embedded_state_text(soup: BeautifulSoup) -> str:
    """Extract readable text from JSON-LD, __NEXT_DATA__, or window.__INITIAL_STATE__."""
    snippets: list[str] = []
    decoder = json.JSONDecoder()

    for script in soup.find_all("script"):
        raw = script.string if script.string is not None else script.get_text()
        if not raw or not raw.strip():
            continue
        text = raw.strip()
        script_id = (script.get("id") or "").strip()
        script_type = (script.get("type") or "").strip().lower()

        if script_id == "__NEXT_DATA__" or script_type == "application/ld+json":
            try:
                parsed = json.loads(text)
                _collect_json_strings(parsed, snippets)
            except (json.JSONDecodeError, TypeError):
                pass
            continue

        match = _INITIAL_STATE_RE.search(text)
        if match is not None:
            try:
                parsed, _ = decoder.raw_decode(text, match.end())
                _collect_json_strings(parsed, snippets)
            except (json.JSONDecodeError, TypeError):
                pass

    return _normalize_whitespace(" ".join(snippets))


def detect_dynamic_suspected(soup: BeautifulSoup, visible_text: str) -> bool:
    """Flag dynamic_suspected when visible text is short and JS/SPA indicators exist."""
    if len(visible_text) >= 200:
        return False

    has_scripts = soup.find("script") is not None
    has_empty_app_root = any(
        (el := soup.find(id=root_id)) is not None
        and not _normalize_whitespace(el.get_text(" ", strip=True))
        for root_id in _APP_ROOT_IDS
    )
    noscript_js = any(
        "enable javascript" in tag.get_text(" ", strip=True).lower()
        for tag in soup.find_all("noscript")
    )
    body_js = "enable javascript" in visible_text.lower()
    return has_scripts or has_empty_app_root or noscript_js or body_js


@dataclass(frozen=True, slots=True)
class PageParts:
    """Un-assembled extraction of one document or one fragment of it.

    ``extract_full_page_data`` = ``assemble_page_data(extract_page_parts(...))``.
    Intra-page divide-and-conquer (crawler.intrapage) extracts parts per
    fragment in parallel and merges them in document order before assembling.
    """

    title: str | None
    meta_description: str | None
    canonical_url: str | None
    html_lang: str
    h1: tuple[str, ...]
    h2: tuple[str, ...]
    h3: tuple[str, ...]
    link_count: int
    links: tuple[dict[str, Any], ...]
    images: tuple[dict[str, str], ...]
    embedded_text: str
    raw_visible_text: str
    dynamic_suspected: bool


def extract_full_page_data(
    html: str | bytes,
    *,
    base_url: str = "",
) -> ExtractedPageData:
    """Extract metadata, headings, normalized text, links, images, and page type."""
    return assemble_page_data(extract_page_parts(html, base_url=base_url))


def assemble_page_data(parts: PageParts) -> ExtractedPageData:
    visible_text = parts.raw_visible_text
    if parts.embedded_text:
        visible_text = _normalize_whitespace(f"{parts.raw_visible_text} {parts.embedded_text}")
    return ExtractedPageData(
        title=parts.title or "",
        meta_description=parts.meta_description or "",
        canonical_url=parts.canonical_url or "",
        html_lang=parts.html_lang,
        h1=parts.h1,
        h2=parts.h2,
        h3=parts.h3,
        text=visible_text,
        word_count=len(visible_text.split()) if visible_text else 0,
        link_count=parts.link_count,
        links=parts.links,
        images=parts.images,
        content_hash=compute_normalized_hash(visible_text),
        page_type="dynamic_suspected" if parts.dynamic_suspected else "static",
        has_embedded_state=bool(parts.embedded_text),
    )


def extract_page_parts(html: str | bytes, *, base_url: str = "") -> PageParts:
    """Parse one document (or fragment); ``None`` marks fields not present."""
    soup = BeautifulSoup(html, BS4_PARSER)

    title: str | None = None
    if soup.title is not None:
        title = _normalize_whitespace(soup.title.get_text(" ", strip=True))

    meta_description: str | None = None
    meta_tag = soup.find(
        "meta",
        attrs={"name": lambda val: isinstance(val, str) and val.strip().lower() == "description"},
    )
    if meta_tag is not None:
        meta_description = ""  # tag present: later fragments must not override it
        content_attr = meta_tag.get("content")
        if isinstance(content_attr, str):
            meta_description = _normalize_whitespace(content_attr)

    canonical_url: str | None = None
    canon_tag = soup.find(
        "link",
        attrs={
            "rel": lambda rel: (
                isinstance(rel, (list, tuple))
                and any(isinstance(r, str) and r.strip().lower() == "canonical" for r in rel)
            )
            or (isinstance(rel, str) and rel.strip().lower() == "canonical")
        },
    )
    if canon_tag is not None:
        canonical_url = ""
        href_attr = canon_tag.get("href")
        if isinstance(href_attr, str) and href_attr.strip():
            canonical_url = (
                urljoin(base_url, href_attr.strip()) if base_url else href_attr.strip()
            )

    html_lang = ""
    html_tag = soup.find("html")
    if html_tag is not None:
        lang_attr = html_tag.get("lang")
        if isinstance(lang_attr, str):
            html_lang = _normalize_whitespace(lang_attr)

    h1 = tuple(
        t
        for tag in soup.find_all("h1")
        if (t := _normalize_whitespace(tag.get_text(" ", strip=True)))
    )
    h2 = tuple(
        t
        for tag in soup.find_all("h2")
        if (t := _normalize_whitespace(tag.get_text(" ", strip=True)))
    )
    h3 = tuple(
        t
        for tag in soup.find_all("h3")
        if (t := _normalize_whitespace(tag.get_text(" ", strip=True)))
    )

    base_host = urlsplit(base_url).netloc.lower() if base_url else ""
    anchor_tags = soup.find_all("a", href=True)
    link_count = len(anchor_tags)
    extracted_links: list[dict[str, Any]] = []
    for tag in anchor_tags:
        raw_href = tag.get("href")
        if not isinstance(raw_href, str):
            continue
        href = raw_href.strip()
        resolved = urljoin(base_url, href) if base_url else href
        anchor_text = _normalize_whitespace(tag.get_text(" ", strip=True))
        link_host = urlsplit(resolved).netloc.lower()
        is_internal = bool(base_host and link_host == base_host)
        extracted_links.append(
            {
                "url": resolved,
                "text": anchor_text,
                "internal": is_internal,
            }
        )

    extracted_images: list[dict[str, str]] = []
    for img in soup.find_all("img"):
        raw_src = img.get("src")
        src = ""
        if isinstance(raw_src, str) and raw_src.strip():
            src = urljoin(base_url, raw_src.strip()) if base_url else raw_src.strip()
        raw_alt = img.get("alt")
        alt = _normalize_whitespace(raw_alt) if isinstance(raw_alt, str) else ""
        if src or alt:
            extracted_images.append({"src": src, "alt": alt})

    embedded_text = extract_embedded_state_text(soup)

    # Check raw DOM indicators before removing script/noscript tags.
    soup_copy_for_text = BeautifulSoup(str(soup), BS4_PARSER)
    for hidden in soup_copy_for_text(["script", "style", "noscript"]):
        hidden.decompose()
    raw_visible_text = _normalize_whitespace(soup_copy_for_text.get_text(" ", strip=True))

    return PageParts(
        title=title,
        meta_description=meta_description,
        canonical_url=canonical_url,
        html_lang=html_lang,
        h1=h1,
        h2=h2,
        h3=h3,
        link_count=link_count,
        links=tuple(extracted_links),
        images=tuple(extracted_images),
        embedded_text=embedded_text,
        raw_visible_text=raw_visible_text,
        dynamic_suspected=detect_dynamic_suspected(soup, raw_visible_text),
    )


def extract_page_info(html: str | bytes) -> tuple[str, int]:
    """Extract normalized page title and hyperlink count from HTML content."""
    data = extract_full_page_data(html)
    return data.title, data.link_count


def _error_result(
    entry: UrlEntry,
    *,
    start: float,
    error: str,
    status: int | str = "",
    final_url: str = "",
    content_type: str = "",
    page_size_bytes: int = 0,
    fetch_ms: float = 0.0,
) -> CrawlResult:
    return CrawlResult(
        id=entry.id,
        url=entry.url,
        title="",
        status=status,
        link_count=0,
        fetch_duration=time.perf_counter() - start,
        error=error,
        final_url=final_url,
        content_type=content_type,
        page_size_bytes=page_size_bytes,
        fetch_ms=fetch_ms,
        parse_ms=0.0,
        worker=threading.current_thread().name,
        crawled_at=_utc_now_iso(),
        depth=entry.depth,
        parent_url=entry.parent_url,
    )


class _RequestDeadlineError(Exception):
    """Raised when a streaming response exceeds the total per-request deadline."""


def _iter_response_chunks(response: requests.Response, chunk_size: int = 16384) -> Iterable[bytes]:
    """Yield response chunks immediately on arrival when possible (read1), else stream."""
    raw = getattr(response, "raw", None)
    if (
        raw is not None
        and hasattr(raw, "read1")
        and not getattr(raw, "chunked", False)
    ):
        while True:
            data = raw.read1(chunk_size, decode_content=True)
            if not data:
                break
            yield data
        return
    yield from response.iter_content(chunk_size=chunk_size)


def _stream_response_body(
    response: requests.Response,
    *,
    max_bytes: int,
    deadline: float,
) -> tuple[bytes, bool, int]:
    """Read a streamed response up to max_bytes while enforcing a total deadline."""
    raw_cl = response.headers.get("Content-Length", "")
    declared_len = -1
    if raw_cl.strip().isdigit():
        declared_len = int(raw_cl.strip())

    chunks: list[bytes] = []
    bytes_read = 0
    truncated = False

    for chunk in _iter_response_chunks(response, chunk_size=16384):
        if time.monotonic() > deadline:
            raise _RequestDeadlineError("Total per-request deadline exceeded")
        if not chunk:
            continue
        if bytes_read >= max_bytes:
            truncated = True
            break
        remaining = max_bytes - bytes_read
        if len(chunk) > remaining:
            chunks.append(chunk[:remaining])
            bytes_read += remaining
            truncated = True
            break
        chunks.append(chunk)
        bytes_read += len(chunk)

    if time.monotonic() > deadline and not truncated:
        raise _RequestDeadlineError("Total per-request deadline exceeded")

    page_size_bytes = max(bytes_read, declared_len) if declared_len >= 0 else bytes_read
    return b"".join(chunks), truncated, page_size_bytes


@dataclass(frozen=True, slots=True)
class FetchedPage:
    """A successfully fetched HTML response handed from the fetch stage to the parse stage.

    Immutable. In ``--parse-mode thread|process`` it is what fetcher threads put
    on the bounded parse queue; only ``raw_bytes`` and ``final_url`` cross a
    process boundary (see ``crawler.pipeline.ParseJob``).
    """

    entry: UrlEntry
    start_perf: float
    t_start_rel: float
    worker: str
    status_code: int
    final_url: str
    mime_type: str
    encoding: str
    etag: str
    last_modified: str
    raw_bytes: bytes
    truncated: bool
    page_size_bytes: int
    fetch_ms: float
    host_key: str
    effective_delay: float


def emit_task_finished(
    on_event: EventCallback | EventEmitter | None,
    result: CrawlResult,
    *,
    t_start_rel: float,
    run_start_perf: float | None,
    **extra: Any,
) -> CrawlResult:
    """Emit the per-URL ``task_finished`` event (no-op without a listener)."""
    if on_event is not None:
        t_end_rel = (
            round(max(0.0, time.perf_counter() - run_start_perf), 6)
            if run_start_perf is not None
            else round(result.fetch_duration, 6)
        )
        emit_event(
            on_event,
            "task_finished",
            run_start_perf=run_start_perf,
            id=result.id,
            url=result.url,
            depth=result.depth,
            worker=result.worker,
            t_start=t_start_rel,
            t_end=t_end_rel,
            fetch_ms=round(result.fetch_ms, 3),
            parse_ms=round(result.parse_ms, 3),
            status=result.status,
            bytes=result.page_size_bytes,
            page_type=result.page_type,
            error=result.error,
            **extra,
        )
    return result


def fetch_page(
    entry: UrlEntry,
    *,
    session: requests.Session,
    timeout: float = DEFAULT_TIMEOUT,
    min_delay: float = DEFAULT_DELAY,
    max_retries: int = DEFAULT_RETRIES,
    respect_robots: bool = True,
    robots_cache: RobotsPolicyCache,
    rate_limiter: HostRateLimiter,
    user_agent: str = DEFAULT_USER_AGENT,
    snapshot_hint: SnapshotHint | None = None,
    stability_check: bool = False,
    max_bytes: int = DEFAULT_MAX_BYTES,
    autothrottle: AutoThrottleController | None = None,
    on_event: EventCallback | EventEmitter | None = None,
    run_start_perf: float | None = None,
) -> CrawlResult | FetchedPage:
    """Fetch stage: validation, robots.txt, politeness wait, streamed GET with retries.

    Returns a final ``CrawlResult`` (already reported via ``task_finished``)
    for every outcome that needs no HTML parsing (invalid URL, robots block,
    network error, timeout, HTTP >= 400, non-HTML, 304 Not Modified), or a
    ``FetchedPage`` carrying the raw HTML bytes for the parse stage.
    """
    start = time.perf_counter()
    worker_name = threading.current_thread().name
    t_start_rel = (
        round(max(0.0, start - run_start_perf), 6)
        if run_start_perf is not None
        else 0.0
    )
    emit_event(
        on_event,
        "task_started",
        run_start_perf=run_start_perf,
        id=entry.id,
        url=entry.url,
        depth=entry.depth,
        worker=worker_name,
        t_start=t_start_rel,
    )

    def _finish(result: CrawlResult) -> CrawlResult:
        return emit_task_finished(
            on_event, result, t_start_rel=t_start_rel, run_start_perf=run_start_perf
        )

    is_valid, validation_error = validate_url(entry.url)
    if not is_valid:
        return _finish(_error_result(entry, start=start, error=validation_error))

    parsed = urlsplit(entry.url)
    host_key = f"{parsed.scheme.lower()}://{parsed.netloc}"

    crawl_delay: float | None = None
    if respect_robots:
        allowed, crawl_delay = robots_cache.check_url(entry.url, session, timeout)
        if not allowed:
            return _finish(_error_result(entry, start=start, error="Blocked by robots.txt"))

    effective_delay = max(min_delay, crawl_delay or 0.0)
    delay_reason = (
        "crawl_delay"
        if crawl_delay is not None and crawl_delay > min_delay
        else "polite"
    )
    attempts = max_retries + 1

    req_headers: dict[str, str] = {"User-Agent": user_agent}
    if snapshot_hint is not None and not stability_check:
        if snapshot_hint.etag:
            req_headers["If-None-Match"] = snapshot_hint.etag
        if snapshot_hint.last_modified:
            req_headers["If-Modified-Since"] = snapshot_hint.last_modified

    for attempt in range(attempts):
        if autothrottle is not None:
            wait_delay, wait_reason, blocked_until = autothrottle.current_delay(
                host_key, crawl_delay=crawl_delay
            )
            rate_limiter.wait_for_host(
                host_key,
                wait_delay,
                on_event=on_event,
                run_start_perf=run_start_perf,
                reason=wait_reason,
                min_not_before=blocked_until,
            )
        else:
            rate_limiter.wait_for_host(
                host_key,
                effective_delay,
                on_event=on_event,
                run_start_perf=run_start_perf,
                reason=delay_reason,
            )

        fetch_start = time.perf_counter()
        request_deadline = time.monotonic() + timeout
        raw_bytes = b""
        truncated = False
        page_size_bytes = 0
        status_code = 0
        final_url = entry.url
        mime_type = ""
        resp_etag = ""
        resp_last_mod = ""
        encoding = "utf-8"
        reason_phrase = ""
        should_retry = False
        retry_after_s: float | None = None

        try:
            with session.get(
                entry.url,
                timeout=timeout,
                headers=req_headers,
                proxies=_proxies_for_url(entry.url),
                stream=True,
            ) as response:
                status_code = response.status_code
                retry_after_s = parse_retry_after(response.headers.get("Retry-After"))
                if status_code in RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                    should_retry = True
                else:
                    resp_etag = response.headers.get("ETag", "")
                    resp_last_mod = response.headers.get("Last-Modified", "")
                    final_url = response.url or entry.url
                    raw_content_type = response.headers.get("Content-Type", "")
                    mime_type = raw_content_type.split(";", 1)[0].strip().lower()
                    encoding = response.encoding or "utf-8"
                    reason_phrase = response.reason or ""

                    if status_code == 304 and snapshot_hint is not None:
                        fetch_ms = (time.perf_counter() - fetch_start) * 1000.0
                        if autothrottle is not None:
                            autothrottle.record_outcome(
                                host_key,
                                latency_s=fetch_ms / 1000.0,
                                status_code=304,
                                retry_after_s=retry_after_s,
                                crawl_delay=crawl_delay,
                                on_event=on_event,
                                run_start_perf=run_start_perf,
                            )
                        return _finish(
                            CrawlResult(
                                id=entry.id,
                                url=entry.url,
                                title=snapshot_hint.title,
                                status=304,
                                link_count=snapshot_hint.link_count,
                                fetch_duration=time.perf_counter() - start,
                                error="",
                                final_url=snapshot_hint.final_url or entry.url,
                                content_type=snapshot_hint.content_type,
                                meta_description=snapshot_hint.meta_description,
                                canonical_url=snapshot_hint.canonical_url,
                                html_lang=snapshot_hint.html_lang,
                                text=snapshot_hint.text,
                                word_count=snapshot_hint.word_count,
                                page_size_bytes=snapshot_hint.page_size_bytes,
                                truncated=False,
                                content_hash=snapshot_hint.content_hash,
                                page_type=snapshot_hint.page_type,
                                fetch_ms=fetch_ms,
                                parse_ms=0.0,
                                worker=worker_name,
                                crawled_at=_utc_now_iso(),
                                depth=entry.depth,
                                parent_url=entry.parent_url,
                                etag=resp_etag or snapshot_hint.etag,
                                last_modified=resp_last_mod or snapshot_hint.last_modified,
                                change_status="unchanged",
                                volatile=False,
                            )
                        )

                    if status_code < 400 and (
                        not mime_type or mime_type in HTML_CONTENT_TYPES
                    ):
                        raw_bytes, truncated, page_size_bytes = _stream_response_body(
                            response,
                            max_bytes=max_bytes,
                            deadline=request_deadline,
                        )
                    else:
                        raw_cl = response.headers.get("Content-Length", "")
                        if raw_cl.strip().isdigit():
                            page_size_bytes = int(raw_cl.strip())

            fetch_ms = (time.perf_counter() - fetch_start) * 1000.0
            if autothrottle is not None:
                autothrottle.record_outcome(
                    host_key,
                    latency_s=fetch_ms / 1000.0,
                    status_code=status_code,
                    retry_after_s=retry_after_s,
                    crawl_delay=crawl_delay,
                    on_event=on_event,
                    run_start_perf=run_start_perf,
                )
        except (requests.Timeout, _RequestDeadlineError):
            fetch_ms = (time.perf_counter() - fetch_start) * 1000.0
            if autothrottle is not None:
                autothrottle.record_outcome(
                    host_key,
                    latency_s=fetch_ms / 1000.0,
                    status_code=0,
                    timed_out=True,
                    crawl_delay=crawl_delay,
                    on_event=on_event,
                    run_start_perf=run_start_perf,
                )
            if attempt + 1 < attempts:
                if autothrottle is None:
                    time.sleep(0.1 * (attempt + 1))
                continue
            return _finish(
                _error_result(
                    entry,
                    start=start,
                    error=f"Request timed out after {timeout}s",
                    fetch_ms=fetch_ms,
                )
            )
        except requests.ConnectionError as exc:
            fetch_ms = (time.perf_counter() - fetch_start) * 1000.0
            if autothrottle is not None:
                autothrottle.record_outcome(
                    host_key,
                    latency_s=fetch_ms / 1000.0,
                    status_code=0,
                    crawl_delay=crawl_delay,
                    on_event=on_event,
                    run_start_perf=run_start_perf,
                )
            if attempt + 1 < attempts:
                time.sleep(0.1 * (attempt + 1))
                continue
            return _finish(
                _error_result(
                    entry,
                    start=start,
                    error=f"Connection error: {exc}",
                    fetch_ms=fetch_ms,
                )
            )
        except requests.RequestException as exc:
            fetch_ms = (time.perf_counter() - fetch_start) * 1000.0
            return _finish(
                _error_result(
                    entry,
                    start=start,
                    error=f"Request error: {exc}",
                    fetch_ms=fetch_ms,
                )
            )

        if should_retry:
            if autothrottle is None:
                wait_retry = max(0.1 * (attempt + 1), retry_after_s or 0.0)
                time.sleep(wait_retry)
            continue

        if status_code >= 400:
            reason = f" {reason_phrase}" if reason_phrase else ""
            return _finish(
                _error_result(
                    entry,
                    start=start,
                    status=status_code,
                    final_url=final_url,
                    content_type=mime_type,
                    page_size_bytes=page_size_bytes,
                    fetch_ms=fetch_ms,
                    error=f"HTTP error: {status_code}{reason}",
                )
            )

        if mime_type and mime_type not in HTML_CONTENT_TYPES:
            return _finish(
                _error_result(
                    entry,
                    start=start,
                    status=status_code,
                    final_url=final_url,
                    content_type=mime_type,
                    page_size_bytes=page_size_bytes,
                    fetch_ms=fetch_ms,
                    error=f"Non-HTML content-type: {mime_type}",
                )
            )

        return FetchedPage(
            entry=entry,
            start_perf=start,
            t_start_rel=t_start_rel,
            worker=worker_name,
            status_code=status_code,
            final_url=final_url,
            mime_type=mime_type,
            encoding=encoding,
            etag=resp_etag,
            last_modified=resp_last_mod,
            raw_bytes=raw_bytes,
            truncated=truncated,
            page_size_bytes=page_size_bytes,
            fetch_ms=fetch_ms,
            host_key=host_key,
            effective_delay=effective_delay,
        )

    raise RuntimeError("Unreachable retry loop termination")


def should_render_page(extracted: ExtractedPageData, render_mode: str) -> bool:
    """Whether the parsed page must go through the browser-render stage."""
    return render_mode == "always" or (
        render_mode == "auto"
        and extracted.page_type == "dynamic_suspected"
        and not extracted.has_embedded_state
    )


def finish_fetched_page(
    fetched: FetchedPage,
    extracted: ExtractedPageData,
    parse_ms: float,
    *,
    save_html: bool = False,
    render_mode: str = DEFAULT_RENDER_MODE,
    render_manager: RenderManager | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    stability_check: bool = False,
    stability_delay: float = DEFAULT_STABILITY_DELAY,
    session: requests.Session | None = None,
    rate_limiter: HostRateLimiter | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
    max_bytes: int = DEFAULT_MAX_BYTES,
    on_event: EventCallback | EventEmitter | None = None,
    run_start_perf: float | None = None,
    worker: str | None = None,
    queue_wait_ms: float = 0.0,
    ipc_ms: float = 0.0,
    parse_worker: str = "",
    route: str = "",
    **event_extra: Any,
) -> CrawlResult:
    """Post-parse stage: optional render + re-parse, optional stability re-fetch, build record."""
    final_url = fetched.final_url
    page_type = extracted.page_type
    page_size_bytes = fetched.page_size_bytes

    raw_html: str | None = None
    if save_html:
        raw_html = fetched.raw_bytes.decode(fetched.encoding, errors="replace")

    if should_render_page(extracted, render_mode):
        owns_rm = render_manager is None
        active_rm = (
            render_manager
            if render_manager is not None
            else RenderManager(DEFAULT_RENDER_WORKERS)
        )
        try:
            rendered = active_rm.render_url(final_url, timeout=timeout)
            if rendered is not None:
                rendered_html, rendered_url = rendered
                final_url = rendered_url or final_url
                reparse_start = time.perf_counter()
                extracted = extract_full_page_data(rendered_html, base_url=final_url)
                parse_ms += (time.perf_counter() - reparse_start) * 1000.0
                page_type = "dynamic_rendered"
                page_size_bytes = max(
                    page_size_bytes,
                    len(rendered_html.encode("utf-8", errors="replace")),
                )
                if save_html:
                    raw_html = rendered_html
        except Exception:
            pass
        finally:
            if owns_rm:
                active_rm.close()

    volatile = False
    if stability_check:
        if session is None or rate_limiter is None:
            raise ValueError("stability_check requires the fetch session and rate limiter")
        if stability_delay > 0:
            time.sleep(stability_delay)
        rate_limiter.wait_for_host(fetched.host_key, fetched.effective_delay)
        entry = fetched.entry
        try:
            second_deadline = time.monotonic() + timeout
            with session.get(
                entry.url,
                timeout=timeout,
                headers={"User-Agent": user_agent},
                proxies=_proxies_for_url(entry.url),
                stream=True,
            ) as second_resp:
                if second_resp.status_code < 400:
                    second_bytes, _, _ = _stream_response_body(
                        second_resp,
                        max_bytes=max_bytes,
                        deadline=second_deadline,
                    )
                    second_extracted = extract_full_page_data(
                        second_bytes,
                        base_url=second_resp.url or final_url,
                    )
                    volatile = second_extracted.content_hash != extracted.content_hash
        except (requests.RequestException, _RequestDeadlineError):
            pass

    entry = fetched.entry
    result = CrawlResult(
        id=entry.id,
        url=entry.url,
        title=extracted.title,
        status=fetched.status_code,
        link_count=extracted.link_count,
        fetch_duration=time.perf_counter() - fetched.start_perf,
        error="",
        final_url=final_url,
        content_type=fetched.mime_type,
        meta_description=extracted.meta_description,
        canonical_url=extracted.canonical_url,
        html_lang=extracted.html_lang,
        h1=extracted.h1,
        h2=extracted.h2,
        h3=extracted.h3,
        text=extracted.text,
        word_count=extracted.word_count,
        links=extracted.links,
        images=extracted.images,
        page_size_bytes=page_size_bytes,
        truncated=fetched.truncated,
        content_hash=extracted.content_hash,
        page_type=page_type,
        fetch_ms=fetched.fetch_ms,
        parse_ms=parse_ms,
        worker=worker if worker is not None else fetched.worker,
        crawled_at=_utc_now_iso(),
        depth=entry.depth,
        parent_url=entry.parent_url,
        etag=fetched.etag,
        last_modified=fetched.last_modified,
        change_status="",
        volatile=volatile,
        raw_html=raw_html,
        queue_wait_ms=queue_wait_ms,
        ipc_ms=ipc_ms,
        parse_worker=parse_worker,
        route=route,
    )
    if route:
        event_extra.setdefault("route", route)
    if parse_worker:
        event_extra.setdefault("queue_wait_ms", round(queue_wait_ms, 3))
        event_extra.setdefault("ipc_ms", round(ipc_ms, 3))
        event_extra.setdefault("parse_worker", parse_worker)
    return emit_task_finished(
        on_event,
        result,
        t_start_rel=fetched.t_start_rel,
        run_start_perf=run_start_perf,
        **event_extra,
    )


def crawl_url(
    entry: UrlEntry,
    *,
    session: requests.Session | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    min_delay: float = DEFAULT_DELAY,
    max_retries: int = DEFAULT_RETRIES,
    respect_robots: bool = True,
    robots_cache: RobotsPolicyCache | None = None,
    rate_limiter: HostRateLimiter | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
    save_html: bool = False,
    render_mode: str = DEFAULT_RENDER_MODE,
    render_manager: RenderManager | None = None,
    snapshot_hint: SnapshotHint | None = None,
    stability_check: bool = False,
    stability_delay: float = DEFAULT_STABILITY_DELAY,
    max_bytes: int = DEFAULT_MAX_BYTES,
    autothrottle: AutoThrottleController | None = None,
    on_event: EventCallback | EventEmitter | None = None,
    run_start_perf: float | None = None,
) -> CrawlResult:
    """Fetch a single URL and extract full page metadata without following links.

    Inline (``--parse-mode inline``) composition of the three stages in the
    calling thread: :func:`fetch_page` -> :func:`extract_full_page_data` ->
    :func:`finish_fetched_page`. Streams responses up to max_bytes while
    enforcing a total per-request deadline (timeout), handling invalid URLs,
    robots.txt disallowances, errors, non-HTML responses, optional JS
    rendering, conditional GET, and stability checks gracefully.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")
    if max_bytes < 1:
        raise ValueError("max_bytes must be >= 1")
    if render_mode not in RENDER_MODES:
        raise ValueError(f"Unsupported render_mode {render_mode!r}; expected {RENDER_MODES}")

    owns_session = session is None
    active_session = session if session is not None else requests.Session()
    active_robots = robots_cache if robots_cache is not None else RobotsPolicyCache(user_agent)
    active_limiter = rate_limiter if rate_limiter is not None else HostRateLimiter()

    try:
        outcome = fetch_page(
            entry,
            session=active_session,
            timeout=timeout,
            min_delay=min_delay,
            max_retries=max_retries,
            respect_robots=respect_robots,
            robots_cache=active_robots,
            rate_limiter=active_limiter,
            user_agent=user_agent,
            snapshot_hint=snapshot_hint,
            stability_check=stability_check,
            max_bytes=max_bytes,
            autothrottle=autothrottle,
            on_event=on_event,
            run_start_perf=run_start_perf,
        )
        if isinstance(outcome, CrawlResult):
            return outcome

        parse_start = time.perf_counter()
        extracted = extract_full_page_data(outcome.raw_bytes, base_url=outcome.final_url)
        parse_ms = (time.perf_counter() - parse_start) * 1000.0

        return finish_fetched_page(
            outcome,
            extracted,
            parse_ms,
            save_html=save_html,
            render_mode=render_mode,
            render_manager=render_manager,
            timeout=timeout,
            stability_check=stability_check,
            stability_delay=stability_delay,
            session=active_session,
            rate_limiter=active_limiter,
            user_agent=user_agent,
            max_bytes=max_bytes,
            on_event=on_event,
            run_start_perf=run_start_perf,
        )
    finally:
        if owns_session:
            active_session.close()


def write_results_csv(output_path: str | Path, results: Iterable[CrawlResult]) -> None:
    """Write ordered CrawlResult records once to a CSV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for record in results:
            writer.writerow(record.to_csv_row())


def write_pages_jsonl(output_path: str | Path, results: Iterable[CrawlResult]) -> None:
    """Write full extracted page records once to a JSON Lines file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in results:
            handle.write(json.dumps(record.to_jsonl_dict(), ensure_ascii=False) + "\n")


def write_saved_html_files(
    html_dir: str | Path,
    results: Iterable[CrawlResult],
) -> None:
    """Write raw HTML payloads returned by workers once on the main thread."""
    directory = Path(html_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for record in results:
        if record.raw_html is not None:
            file_path = directory / f"{record.id:04d}.html"
            file_path.write_text(record.raw_html, encoding="utf-8")


def write_crawl_outputs(
    output_csv: str | Path,
    results: Sequence[CrawlResult],
    *,
    pages_jsonl_path: str | Path | None = None,
    save_html: bool = False,
    html_dir: str | Path | None = None,
) -> None:
    """Write results.csv, pages.jsonl, and optional raw HTML files on the main thread."""
    csv_path = Path(output_csv)
    write_results_csv(csv_path, results)
    jsonl_target = (
        Path(pages_jsonl_path)
        if pages_jsonl_path is not None
        else csv_path.with_name("pages.jsonl")
    )
    write_pages_jsonl(jsonl_target, results)
    if save_html:
        target_html_dir = (
            Path(html_dir) if html_dir is not None else csv_path.with_name("pages")
        )
        write_saved_html_files(target_html_dir, results)


def run_monitored_crawl(
    entries: Sequence[UrlEntry],
    crawl_once_fn: Any,
    output_path: str | Path,
    *,
    snapshot_dir: str | Path | None = None,
    changes_csv_path: str | Path | None = None,
    pages_jsonl_path: str | Path | None = None,
    save_html: bool = False,
    html_dir: str | Path | None = None,
    monitor_runs: int = 1,
    monitor_interval: float = 0.0,
    on_event: EventCallback | EventEmitter | None = None,
) -> list[CrawlResult]:
    """Orchestrate 1..N crawl runs, snapshot diffs, and file outputs on the main thread."""
    if monitor_runs < 1:
        raise ValueError("monitor_runs must be >= 1")
    if monitor_interval < 0:
        raise ValueError("monitor_interval must be >= 0")

    csv_path = Path(output_path)
    previous_hints: dict[str, SnapshotHint] = (
        load_snapshot_hints(snapshot_dir, [entry.url for entry in entries])
        if snapshot_dir is not None
        else {}
    )
    resolved_changes_csv = (
        Path(changes_csv_path)
        if changes_csv_path is not None
        else (
            csv_path.with_name("changes.csv")
            if (snapshot_dir is not None or monitor_runs > 1)
            else None
        )
    )

    final_results: list[CrawlResult] = []
    if monitor_runs > 1:
        print("Run | Total | New | Unchanged | Changed | Volatile | Failed")
        print("----+-------+-----+-----------+---------+----------+-------")

    for run_idx in range(1, monitor_runs + 1):
        if run_idx > 1 and monitor_interval > 0:
            time.sleep(monitor_interval)

        raw_results = crawl_once_fn(previous_hints)
        if snapshot_dir is not None or monitor_runs > 1 or resolved_changes_csv is not None:
            final_results, counts = evaluate_and_update_snapshots(
                raw_results,
                previous_hints=previous_hints,
                snapshot_dir=snapshot_dir,
                changes_csv_path=resolved_changes_csv,
            )
            if on_event is not None:
                for res in final_results:
                    emit_event(
                        on_event,
                        "change_detected",
                        id=res.id,
                        url=res.url,
                        change_status=res.change_status,
                        volatile=res.volatile,
                    )
            if monitor_runs > 1:
                print(
                    f"{run_idx:3d} | {counts['total']:5d} | {counts['new']:3d} | "
                    f"{counts['unchanged']:9d} | {counts['changed']:7d} | "
                    f"{counts['volatile']:8d} | {counts['failed']:6d}"
                )
        else:
            final_results = list(raw_results)

    write_crawl_outputs(
        csv_path,
        final_results,
        pages_jsonl_path=pages_jsonl_path,
        save_html=save_html,
        html_dir=html_dir,
    )
    return final_results


def order_entries_for_largest_first(
    entries: Sequence[UrlEntry],
    *,
    snapshot_hints: dict[str, SnapshotHint] | None = None,
    size_hints: dict[str, int] | None = None,
) -> list[tuple[int, UrlEntry]]:
    """Return (original_index, entry) sorted descending by known size (LPT)."""
    known_sizes: dict[int, int] = {}
    for idx, entry in enumerate(entries):
        size: int | None = None
        if size_hints is not None and entry.url in size_hints:
            size = size_hints[entry.url]
        elif snapshot_hints is not None and entry.url in snapshot_hints:
            size = snapshot_hints[entry.url].page_size_bytes
        if size is not None and size > 0:
            known_sizes[idx] = size

    default_mid_size = statistics.median(known_sizes.values()) if known_sizes else 0.0
    indexed = list(enumerate(entries))
    indexed.sort(
        key=lambda pair: (-(known_sizes.get(pair[0], default_mid_size)), pair[0])
    )
    return indexed


def compute_worker_metrics(
    results: Sequence[CrawlResult],
    wall_seconds: float,
    max_workers: int,
) -> dict[str, Any]:
    """Compute per-worker busy times, utilization, and load imbalance on the main thread."""
    busy_by_worker: dict[str, float] = {}
    for record in results:
        name = record.worker or "MainThread"
        busy_by_worker[name] = busy_by_worker.get(name, 0.0) + max(0.0, record.fetch_duration)

    pool_slots = max(1, min(max_workers, len(results))) if results else max(1, max_workers)
    busy_values = list(busy_by_worker.values())
    while len(busy_values) < pool_slots:
        busy_values.append(0.0)

    total_busy = sum(busy_values)
    mean_busy = total_busy / len(busy_values) if busy_values else 0.0
    max_busy = max(busy_values) if busy_values else 0.0
    utilization = (total_busy / (pool_slots * wall_seconds)) if wall_seconds > 0 else 0.0
    utilization = min(1.0, max(0.0, utilization))
    imbalance = (max_busy / mean_busy) if mean_busy > 0 else 1.0

    return {
        "workers": max_workers,
        "pool_slots": pool_slots,
        "wall_s": round(wall_seconds, 6),
        "total_busy_s": round(total_busy, 6),
        "mean_busy_s": round(mean_busy, 6),
        "max_busy_s": round(max_busy, 6),
        "utilization": round(utilization, 4),
        "imbalance": round(imbalance, 4),
        "per_worker_busy_s": {k: round(v, 4) for k, v in sorted(busy_by_worker.items())},
    }


def build_cli_summary(results: Sequence[CrawlResult], elapsed: float) -> str:
    """Format a concise summary of a completed crawl run."""
    total = len(results)
    succeeded = sum(1 for item in results if not item.error)
    failed = total - succeeded
    total_fetch_ms = sum(item.fetch_ms for item in results)
    total_parse_ms = sum(item.parse_ms for item in results)
    return (
        f"Crawled {total} URL(s) in {elapsed:.3f}s "
        f"({succeeded} succeeded, {failed} failed; "
        f"sum fetch={total_fetch_ms:.1f}ms, sum parse={total_parse_ms:.1f}ms)"
    )
