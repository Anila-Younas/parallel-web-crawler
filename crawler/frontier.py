"""Main-thread-only Mercator-style crawl frontier with priority front queues and per-host back queues.

Inspired by Mercator (Najork & Heydon, 2001):
- Front queues group discovered URLs into discrete priority tiers (either pure
  FIFO BFS or heuristic priority score).
- Back queues isolate URLs by normalized host/netloc so politeness delays and
  per-host concurrency limits are enforced without blocking other hosts.
- A delayed-host min-heap tracks ``(next_allowed_time, host)`` so the scheduler
  never polls or sleeps unnecessarily while other hosts or in-flight tasks remain.

Only the main/coordinator thread instantiates or mutates ``MercatorFrontier``;
worker threads never touch frontier state.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Iterable, Sequence
from urllib.parse import parse_qsl, urlsplit

from crawler.common import UrlEntry

FRONTIER_MODES: tuple[str, ...] = ("level", "streaming")
DEFAULT_FRONTIER_MODE = "level"

PRIORITY_MODES: tuple[str, ...] = ("bfs", "score")
DEFAULT_PRIORITY_MODE = "bfs"

DEFAULT_PER_HOST_CONCURRENCY = 1
NUM_FRONT_TIERS = 5


def host_key_for_url(url: str) -> str:
    """Return a normalized per-host bucket key for any raw or valid URL."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "__invalid__"
    if not parsed.netloc:
        return "__invalid__"
    return parsed.netloc.lower()


def compute_url_priority(
    url: str,
    *,
    depth: int,
    seed_hosts: set[str] | frozenset[str] = frozenset(),
    focus_keywords: Sequence[str] = (),
) -> tuple[int, float]:
    """Return ``(tier, score)`` for a URL; higher score and tier are higher priority.

    Factors combined in score mode:
    - Shallower depth gets higher priority (``-depth * 10.0``).
    - Same-domain/seed host receives a bonus (``+15.0``).
    - Matching ``focus_keywords`` in URL path/host/query adds ``+25.0`` each.
    - Long URLs and query parameters receive mild penalties to avoid traps.
    """
    score = -float(depth) * 10.0
    lower_url = url.lower()

    host = host_key_for_url(url)
    if host != "__invalid__" and host in seed_hosts:
        score += 15.0

    for kw in focus_keywords:
        token = kw.strip().lower()
        if token and token in lower_url:
            score += 25.0

    try:
        parsed = urlsplit(url)
        query_count = len(parse_qsl(parsed.query, keep_blank_values=True)) if parsed.query else 0
    except ValueError:
        query_count = 0

    if query_count > 0:
        score -= 5.0 + 2.0 * min(query_count, 5)

    score -= min(len(url), 300) * 0.05

    if score >= 25.0:
        tier = 4
    elif score >= 10.0:
        tier = 3
    elif score >= -5.0:
        tier = 2
    elif score >= -20.0:
        tier = 1
    else:
        tier = 0

    return tier, round(score, 4)


@dataclass(frozen=True)
class _QueuedItem:
    sort_key: tuple[float, int, int]
    tier: int
    entry: UrlEntry


class MercatorFrontier:
    """Main-thread-only Mercator frontier coordinating front queues and per-host back queues."""

    def __init__(
        self,
        *,
        priority_mode: str = DEFAULT_PRIORITY_MODE,
        per_host_concurrency: int = DEFAULT_PER_HOST_CONCURRENCY,
        min_delay: float = 0.0,
        seed_hosts: Iterable[str] = (),
        focus_keywords: Sequence[str] = (),
    ) -> None:
        if priority_mode not in PRIORITY_MODES:
            raise ValueError(
                f"priority_mode must be one of {PRIORITY_MODES}, got {priority_mode!r}"
            )
        if per_host_concurrency < 1:
            raise ValueError("per_host_concurrency must be >= 1")
        if min_delay < 0:
            raise ValueError("min_delay must be >= 0")

        self.priority_mode = priority_mode
        self.per_host_concurrency = per_host_concurrency
        self.min_delay = float(min_delay)
        self.seed_hosts: set[str] = {h.lower() for h in seed_hosts if h}
        self.focus_keywords: tuple[str, ...] = tuple(
            kw.strip().lower() for kw in focus_keywords if kw and kw.strip()
        )

        # Front queues (tiers 0..NUM_FRONT_TIERS-1, highest tier selected first).
        self._front_queues: list[list[tuple[tuple[float, int, int], UrlEntry]]] = [
            [] for _ in range(NUM_FRONT_TIERS)
        ]
        # Per-host back queues and heaps.
        self._back_queues: dict[str, list[tuple[tuple[float, int, int], UrlEntry]]] = {}
        self._in_flight: dict[str, int] = {}
        self._next_allowed: dict[str, float] = {}
        self._host_delays: dict[str, float] = {}
        self._delayed_heap: list[tuple[float, str]] = []
        self._delayed_hosts: set[str] = set()
        self._ready_heap: list[tuple[tuple[int, float, int, int], int, str]] = []
        self._ready_seq: dict[str, int] = {}
        self._total_queued: int = 0

    def _make_item(self, entry: UrlEntry) -> _QueuedItem:
        if self.priority_mode == "bfs":
            # Lower depth, then lower discovery ID comes first.
            return _QueuedItem(
                sort_key=(float(entry.depth), entry.depth, entry.id),
                tier=0,
                entry=entry,
            )
        tier, score = compute_url_priority(
            entry.url,
            depth=entry.depth,
            seed_hosts=self.seed_hosts,
            focus_keywords=self.focus_keywords,
        )
        return _QueuedItem(
            sort_key=(-score, entry.depth, entry.id),
            tier=tier,
            entry=entry,
        )

    def _head_ready_key(self, host: str) -> tuple[int, float, int, int]:
        back = self._back_queues[host]
        sort_key, entry = back[0]
        if self.priority_mode == "bfs":
            return (0, float(entry.depth), entry.depth, entry.id)
        tier, _ = compute_url_priority(
            entry.url,
            depth=entry.depth,
            seed_hosts=self.seed_hosts,
            focus_keywords=self.focus_keywords,
        )
        return (-tier, sort_key[0], sort_key[1], sort_key[2])

    def _schedule_ready_host(self, host: str) -> None:
        seq = self._ready_seq.get(host, 0) + 1
        self._ready_seq[host] = seq
        heapq.heappush(self._ready_heap, (self._head_ready_key(host), seq, host))

    def _ensure_host_scheduled(self, host: str, now: float, *, force_ready_rekey: bool = False) -> None:
        back = self._back_queues.get(host)
        if not back:
            return
        if self._in_flight.get(host, 0) >= self.per_host_concurrency:
            return

        ready_at = self._next_allowed.get(host, 0.0)
        if ready_at <= now:
            if host in self._delayed_hosts:
                # Will still be filtered on pop or promoted immediately; push ready too.
                self._delayed_hosts.discard(host)
            if force_ready_rekey or self._ready_seq.get(host, 0) == 0:
                self._schedule_ready_host(host)
        elif host not in self._delayed_hosts:
            self._delayed_hosts.add(host)
            heapq.heappush(self._delayed_heap, (ready_at, host))

    def _drain_front_queues(self, now: float, *, max_moves: int | None = None) -> None:
        moved = 0
        for tier in range(NUM_FRONT_TIERS - 1, -1, -1):
            fq = self._front_queues[tier]
            while fq:
                if max_moves is not None and moved >= max_moves:
                    return
                sort_key, entry = heapq.heappop(fq)
                host = host_key_for_url(entry.url)
                bq = self._back_queues.setdefault(host, [])
                prev_head = bq[0] if bq else None
                heapq.heappush(bq, (sort_key, entry))
                moved += 1
                self._ensure_host_scheduled(
                    host,
                    now,
                    force_ready_rekey=(prev_head is None or bq[0] is not prev_head),
                )

    def _promote_due_hosts(self, now: float) -> None:
        while self._delayed_heap and self._delayed_heap[0][0] <= now:
            _, host = heapq.heappop(self._delayed_heap)
            self._delayed_hosts.discard(host)
            back = self._back_queues.get(host)
            if not back or self._in_flight.get(host, 0) >= self.per_host_concurrency:
                continue
            current_ready = self._next_allowed.get(host, 0.0)
            if current_ready > now:
                self._delayed_hosts.add(host)
                heapq.heappush(self._delayed_heap, (current_ready, host))
                continue
            self._schedule_ready_host(host)

    def push(self, entry: UrlEntry, *, now: float | None = None) -> None:
        """Enqueue a new UrlEntry into the priority front queues."""
        item = self._make_item(entry)
        heapq.heappush(self._front_queues[item.tier], (item.sort_key, item.entry))
        self._total_queued += 1
        if now is not None:
            self._drain_front_queues(now, max_moves=1)

    def push_many(self, entries: Iterable[UrlEntry], *, now: float | None = None) -> None:
        """Enqueue a batch of UrlEntry objects into the front queues."""
        for entry in entries:
            self.push(entry, now=now)

    def pop_ready(self, now: float) -> UrlEntry | None:
        """Pop the highest-priority UrlEntry whose host is due and under concurrency cap."""
        self._drain_front_queues(now)
        self._promote_due_hosts(now)

        while self._ready_heap:
            _, seq, host = heapq.heappop(self._ready_heap)
            if seq != self._ready_seq.get(host, 0):
                continue
            self._ready_seq[host] = 0
            back = self._back_queues.get(host)
            if not back:
                continue
            if self._in_flight.get(host, 0) >= self.per_host_concurrency:
                continue
            ready_at = self._next_allowed.get(host, 0.0)
            if ready_at > now:
                if host not in self._delayed_hosts:
                    self._delayed_hosts.add(host)
                    heapq.heappush(self._delayed_heap, (ready_at, host))
                continue

            _, entry = heapq.heappop(back)
            self._total_queued -= 1
            self._in_flight[host] = self._in_flight.get(host, 0) + 1

            effective_delay = 0.0 if host == "__invalid__" else max(
                self.min_delay, self._host_delays.get(host, 0.0)
            )
            if effective_delay > 0.0:
                self._next_allowed[host] = now + effective_delay

            if back and self._in_flight[host] < self.per_host_concurrency:
                self._ensure_host_scheduled(host, now, force_ready_rekey=True)

            return entry

        return None

    def mark_done(
        self,
        host: str,
        *,
        now: float,
        observed_delay: float | None = None,
    ) -> None:
        """Notify the frontier that one in-flight task for ``host`` finished."""
        current = self._in_flight.get(host, 0)
        if current > 0:
            self._in_flight[host] = current - 1
        if observed_delay is not None and host != "__invalid__":
            self._host_delays[host] = max(0.0, float(observed_delay))
        self._ensure_host_scheduled(host, now, force_ready_rekey=True)

    def set_host_next_allowed(self, host: str, next_allowed_time: float) -> None:
        """Advance a host's earliest dispatch timestamp (e.g. from backoff/Retry-After)."""
        if host == "__invalid__":
            return
        prev = self._next_allowed.get(host, 0.0)
        if next_allowed_time > prev:
            self._next_allowed[host] = next_allowed_time

    def next_ready_time(self) -> float | None:
        """Return earliest timestamp when a queued host will become due, or None if none."""
        while self._delayed_heap:
            ready_at, host = self._delayed_heap[0]
            back = self._back_queues.get(host)
            if not back or self._in_flight.get(host, 0) >= self.per_host_concurrency:
                heapq.heappop(self._delayed_heap)
                self._delayed_hosts.discard(host)
                continue
            return ready_at
        return None

    def queued_count(self) -> int:
        """Return number of URLs currently queued (front + back)."""
        return self._total_queued

    def total_in_flight(self) -> int:
        """Return total tasks currently marked in flight across all hosts."""
        return sum(self._in_flight.values())

    def host_in_flight(self, host: str) -> int:
        """Return current in-flight count for ``host``."""
        return self._in_flight.get(host, 0)

    def has_queued(self) -> bool:
        """Return True if at least one URL remains queued."""
        return self._total_queued > 0

    def is_exhausted(self) -> bool:
        """Return True when no URLs are queued and no tasks are in flight."""
        return self._total_queued == 0 and self.total_in_flight() == 0

    def host_stats(self) -> dict[str, dict[str, float | int]]:
        """Return per-host queue depth, in-flight count, and effective delay for observability."""
        hosts = set(self._back_queues) | set(self._in_flight) | set(self._host_delays)
        snapshot: dict[str, dict[str, float | int]] = {}
        for host in sorted(hosts):
            q_len = len(self._back_queues.get(host, ()))
            inflight = self._in_flight.get(host, 0)
            if q_len == 0 and inflight == 0 and host not in self._host_delays:
                continue
            snapshot[host] = {
                "queued": q_len,
                "in_flight": inflight,
                "delay_s": round(max(self.min_delay, self._host_delays.get(host, 0.0)), 4),
            }
        return snapshot


def parse_focus_keywords(raw: Sequence[str] | str | None) -> tuple[str, ...]:
    """Normalize CLI/dashboard focus keywords from string or sequence."""
    if raw is None:
        return ()
    tokens: list[str] = []
    if isinstance(raw, str):
        parts = raw.replace(",", " ").split()
    else:
        parts = []
        for item in raw:
            parts.extend(str(item).replace(",", " ").split())
    for part in parts:
        cleaned = part.strip().lower()
        if cleaned and cleaned not in tokens:
            tokens.append(cleaned)
    return tuple(tokens)


__all__ = [
    "DEFAULT_FRONTIER_MODE",
    "DEFAULT_PER_HOST_CONCURRENCY",
    "DEFAULT_PRIORITY_MODE",
    "FRONTIER_MODES",
    "MercatorFrontier",
    "PRIORITY_MODES",
    "compute_url_priority",
    "host_key_for_url",
    "parse_focus_keywords",
]
