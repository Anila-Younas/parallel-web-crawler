"""Shared crawling, HTML extraction, politeness, and CSV utilities.

Architectural notes:
- Worker-isolation & single-writer CSV output: workers return one CrawlResult
  record each and never mutate shared output lists or open the CSV file.
- Thread-local requests.Session usage avoids sharing mutable Session state
  (cookies/adapters) across ThreadPoolExecutor worker threads, improving on the
  shared Session pattern observed in references/erikvanzijst-gist/mt.py.
"""

from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

CSV_FIELDNAMES: tuple[str, ...] = (
    "id",
    "url",
    "title",
    "status",
    "link_count",
    "fetch_duration",
    "error",
)

DEFAULT_TIMEOUT: float = 10.0
DEFAULT_DELAY: float = 0.1
DEFAULT_RETRIES: int = 0
DEFAULT_USER_AGENT: str = "CSC440ParallelCrawler/1.0"
HTML_CONTENT_TYPES: frozenset[str] = frozenset({"text/html", "application/xhtml+xml"})
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _proxies_for_url(url: str) -> dict[str, str] | None:
    """Bypass environment HTTP(S)_PROXY for loopback hosts."""
    hostname = (urlsplit(url).hostname or "").lower()
    if hostname in LOOPBACK_HOSTS:
        return {"no_proxy": "127.0.0.1,localhost,::1"}
    return None


@dataclass(frozen=True, slots=True)
class UrlEntry:
    """Validated/queued input URL paired with its stable 1-based input ID."""

    id: int
    url: str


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

    def to_csv_row(self) -> dict[str, object]:
        """Serialize this record into a dict matching CSV_FIELDNAMES."""
        return {
            "id": self.id,
            "url": self.url,
            "title": self.title,
            "status": "" if self.status == "" or self.status is None else self.status,
            "link_count": self.link_count,
            "fetch_duration": f"{self.fetch_duration:.6f}",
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


def load_urls(file_path: str | Path) -> list[UrlEntry]:
    """Load unique non-empty URLs from a text file and assign stable IDs.

    Empty lines are discarded and duplicate lines are removed while preserving
    the order of first appearance. Invalid non-empty URLs are retained with
    their input ID so crawling produces an error row rather than aborting.
    """
    path = Path(file_path)
    seen: set[str] = set()
    entries: list[UrlEntry] = []

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            url = raw_line.strip()
            if not url or url in seen:
                continue
            seen.add(url)
            entries.append(UrlEntry(id=len(entries) + 1, url=url))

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


class HostRateLimiter:
    """Thread-safe per-host polite rate limiter.

    Reserves future dispatch slots under a brief lock and sleeps outside the
    lock so requests targeting different hosts run fully concurrently.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_allowed: dict[str, float] = {}

    def wait_for_host(self, host_key: str, min_delay: float) -> None:
        """Sleep if needed to maintain at least min_delay between requests to host_key."""
        if min_delay <= 0:
            return

        with self._lock:
            now = time.monotonic()
            scheduled = self._next_allowed.get(host_key, now)
            dispatch_at = max(now, scheduled)
            self._next_allowed[host_key] = dispatch_at + min_delay

        sleep_duration = dispatch_at - time.monotonic()
        if sleep_duration > 0:
            time.sleep(sleep_duration)


def extract_page_info(html: str | bytes) -> tuple[str, int]:
    """Extract normalized page title and hyperlink count from HTML content."""
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title is not None:
        raw_title = soup.title.get_text(" ", strip=True)
        title = " ".join(raw_title.split())

    link_count = len(soup.find_all("a", href=True))
    return title, link_count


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
) -> CrawlResult:
    """Fetch a single URL and extract metadata without following links.

    Handles invalid URLs, robots.txt disallowances, timeouts, connection errors,
    HTTP error codes, and non-HTML responses gracefully by returning a populated
    CrawlResult with a descriptive error message. Supports optional bounded
    retries (max_retries) for transient network errors or 429/5xx statuses.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    start = time.perf_counter()

    is_valid, validation_error = validate_url(entry.url)
    if not is_valid:
        return CrawlResult(
            id=entry.id,
            url=entry.url,
            title="",
            status="",
            link_count=0,
            fetch_duration=time.perf_counter() - start,
            error=validation_error,
        )

    parsed = urlsplit(entry.url)
    host_key = f"{parsed.scheme.lower()}://{parsed.netloc}"

    owns_session = session is None
    active_session = session if session is not None else requests.Session()
    active_robots = robots_cache if robots_cache is not None else RobotsPolicyCache(user_agent)
    active_limiter = rate_limiter if rate_limiter is not None else HostRateLimiter()

    try:
        crawl_delay: float | None = None
        if respect_robots:
            allowed, crawl_delay = active_robots.check_url(
                entry.url, active_session, timeout
            )
            if not allowed:
                return CrawlResult(
                    id=entry.id,
                    url=entry.url,
                    title="",
                    status="",
                    link_count=0,
                    fetch_duration=time.perf_counter() - start,
                    error="Blocked by robots.txt",
                )

        effective_delay = max(min_delay, crawl_delay or 0.0)
        attempts = max_retries + 1

        for attempt in range(attempts):
            active_limiter.wait_for_host(host_key, effective_delay)

            try:
                response = active_session.get(
                    entry.url,
                    timeout=timeout,
                    headers={"User-Agent": user_agent},
                    proxies=_proxies_for_url(entry.url),
                )
            except requests.Timeout:
                if attempt + 1 < attempts:
                    time.sleep(0.1 * (attempt + 1))
                    continue
                return CrawlResult(
                    id=entry.id,
                    url=entry.url,
                    title="",
                    status="",
                    link_count=0,
                    fetch_duration=time.perf_counter() - start,
                    error=f"Request timed out after {timeout}s",
                )
            except requests.ConnectionError as exc:
                if attempt + 1 < attempts:
                    time.sleep(0.1 * (attempt + 1))
                    continue
                return CrawlResult(
                    id=entry.id,
                    url=entry.url,
                    title="",
                    status="",
                    link_count=0,
                    fetch_duration=time.perf_counter() - start,
                    error=f"Connection error: {exc}",
                )
            except requests.RequestException as exc:
                return CrawlResult(
                    id=entry.id,
                    url=entry.url,
                    title="",
                    status="",
                    link_count=0,
                    fetch_duration=time.perf_counter() - start,
                    error=f"Request error: {exc}",
                )

            status_code = response.status_code
            if status_code in RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                time.sleep(0.1 * (attempt + 1))
                continue

            if status_code >= 400:
                reason = f" {response.reason}" if response.reason else ""
                return CrawlResult(
                    id=entry.id,
                    url=entry.url,
                    title="",
                    status=status_code,
                    link_count=0,
                    fetch_duration=time.perf_counter() - start,
                    error=f"HTTP error: {status_code}{reason}",
                )

            raw_content_type = response.headers.get("Content-Type", "")
            mime_type = raw_content_type.split(";", 1)[0].strip().lower()
            if mime_type and mime_type not in HTML_CONTENT_TYPES:
                return CrawlResult(
                    id=entry.id,
                    url=entry.url,
                    title="",
                    status=status_code,
                    link_count=0,
                    fetch_duration=time.perf_counter() - start,
                    error=f"Non-HTML content-type: {mime_type}",
                )

            title, link_count = extract_page_info(response.content)
            return CrawlResult(
                id=entry.id,
                url=entry.url,
                title=title,
                status=status_code,
                link_count=link_count,
                fetch_duration=time.perf_counter() - start,
                error="",
            )

        raise RuntimeError("Unreachable retry loop termination")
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


def build_cli_summary(results: Sequence[CrawlResult], elapsed: float) -> str:
    """Format a concise summary of a completed crawl run."""
    total = len(results)
    succeeded = sum(1 for item in results if not item.error)
    failed = total - succeeded
    return (
        f"Crawled {total} URL(s) in {elapsed:.3f}s "
        f"({succeeded} succeeded, {failed} failed)"
    )
