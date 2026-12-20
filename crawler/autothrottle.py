"""Scrapy-inspired adaptive per-host politeness and backoff controller.

Adjusts each host's minimum request interval from observed response latency:
    target_delay = latency_s / target_concurrency
    smoothed = 0.5 * prev_delay + 0.5 * target_delay

Politeness invariants:
- Non-200 HTTP responses never lower the host delay.
- HTTP 429, HTTP 503, and request timeouts trigger exponential backoff.
- HTTP ``Retry-After`` (delta-seconds or HTTP-date) and ``robots.txt``
  ``Crawl-delay`` are honored as floors.
- Thread-safe across concurrent worker threads and readable by the main-thread
  Mercator frontier.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
import threading
import time
from urllib.parse import urlsplit

from crawler.events import EventCallback, EventEmitter, emit_event

DEFAULT_TARGET_CONCURRENCY = 1.0
DEFAULT_MAX_DELAY = 10.0
BACKOFF_STATUS_CODES: frozenset[int] = frozenset({429, 503})


def normalize_throttle_host(host_or_url: str) -> str:
    """Normalize a URL, origin, or hostname into a consistent host key."""
    if "://" in host_or_url:
        try:
            netloc = urlsplit(host_or_url).netloc.lower()
            if netloc:
                return netloc
        except ValueError:
            pass
    return host_or_url.strip().lower() or "__unknown__"


def parse_retry_after(
    header_value: str | None,
    *,
    now_epoch: float | None = None,
) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) into non-negative delay seconds."""
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None

    try:
        seconds = float(raw)
        return max(0.0, seconds)
    except ValueError:
        pass

    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    ref_epoch = time.time() if now_epoch is None else now_epoch
    return max(0.0, dt.timestamp() - ref_epoch)


@dataclass
class _HostThrottleState:
    delay: float
    crawl_delay: float | None = None
    consecutive_backoff: int = 0
    last_reason: str = "polite"
    blocked_until: float = 0.0
    ewma_latency_s: float = 0.0
    samples: int = 0


class AutoThrottleController:
    """Thread-safe adaptive per-host delay & exponential backoff state machine."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        min_delay: float = 0.1,
        max_delay: float = DEFAULT_MAX_DELAY,
        target_concurrency: float = DEFAULT_TARGET_CONCURRENCY,
        smoothing: float = 0.5,
    ) -> None:
        if min_delay < 0:
            raise ValueError("min_delay must be >= 0")
        if max_delay < 0:
            raise ValueError("max_delay must be >= 0")
        if target_concurrency <= 0:
            raise ValueError("target_concurrency must be > 0")
        if not 0.0 < smoothing <= 1.0:
            raise ValueError("smoothing must be in (0, 1]")

        self.enabled = bool(enabled)
        self.min_delay = float(min_delay)
        self.max_delay = max(self.min_delay, float(max_delay))
        self.target_concurrency = float(target_concurrency)
        self.smoothing = float(smoothing)

        self._lock = threading.Lock()
        self._hosts: dict[str, _HostThrottleState] = {}

    def _get_or_init_locked(
        self,
        host_key: str,
        crawl_delay: float | None = None,
    ) -> _HostThrottleState:
        state = self._hosts.get(host_key)
        if state is None:
            floor = max(self.min_delay, crawl_delay or 0.0)
            state = _HostThrottleState(
                delay=floor,
                crawl_delay=crawl_delay,
                last_reason=(
                    "crawl_delay"
                    if crawl_delay is not None and crawl_delay > self.min_delay
                    else "polite"
                ),
            )
            self._hosts[host_key] = state
        elif crawl_delay is not None:
            if state.crawl_delay is None or crawl_delay > state.crawl_delay:
                state.crawl_delay = crawl_delay
            floor = max(self.min_delay, state.crawl_delay)
            if state.delay < floor:
                state.delay = floor
                state.last_reason = "crawl_delay"
        return state

    def current_delay(
        self,
        host_or_url: str,
        *,
        crawl_delay: float | None = None,
    ) -> tuple[float, str, float]:
        """Return ``(delay_s, reason, blocked_until_monotonic)`` for a host."""
        host_key = normalize_throttle_host(host_or_url)
        with self._lock:
            state = self._get_or_init_locked(host_key, crawl_delay=crawl_delay)
            return state.delay, state.last_reason, state.blocked_until

    def record_outcome(
        self,
        host_or_url: str,
        *,
        latency_s: float,
        status_code: int,
        timed_out: bool = False,
        retry_after_s: float | None = None,
        crawl_delay: float | None = None,
        now_monotonic: float | None = None,
        on_event: EventCallback | EventEmitter | None = None,
        run_start_perf: float | None = None,
    ) -> tuple[float, str]:
        """Update host delay after a request attempt and return ``(new_delay_s, reason)``."""
        host_key = normalize_throttle_host(host_or_url)
        now_mono = time.monotonic() if now_monotonic is None else float(now_monotonic)
        clamped_latency = max(0.0, float(latency_s))

        with self._lock:
            state = self._get_or_init_locked(host_key, crawl_delay=crawl_delay)
            floor = max(self.min_delay, state.crawl_delay or 0.0)
            ceiling = max(self.max_delay, floor)

            state.samples += 1
            if state.samples == 1:
                state.ewma_latency_s = clamped_latency
            else:
                state.ewma_latency_s = (
                    (1.0 - self.smoothing) * state.ewma_latency_s
                    + self.smoothing * clamped_latency
                )

            if retry_after_s is not None:
                wait_after = min(ceiling, max(floor, float(retry_after_s)))
                state.blocked_until = max(state.blocked_until, now_mono + wait_after)

            is_backoff_event = timed_out or status_code in BACKOFF_STATUS_CODES
            if not self.enabled and retry_after_s is None and not is_backoff_event:
                state.delay = floor
                state.last_reason = (
                    "crawl_delay"
                    if state.crawl_delay is not None and state.crawl_delay > self.min_delay
                    else "polite"
                )
                return state.delay, state.last_reason

            prev_delay = state.delay
            if is_backoff_event:
                state.consecutive_backoff += 1
                base_step = max(prev_delay, floor, 0.1)
                exp_delay = base_step * 2.0
                if prev_delay <= 0.0:
                    exp_delay = max(floor, 0.1) * (2 ** (state.consecutive_backoff - 1))
                candidate = max(exp_delay, floor)
                if retry_after_s is not None:
                    candidate = max(candidate, float(retry_after_s))
                new_delay = min(ceiling, max(floor, candidate))
                if retry_after_s is not None and retry_after_s >= exp_delay - 1e-9:
                    reason = "retry_after"
                elif timed_out:
                    reason = "timeout_backoff"
                else:
                    reason = "http_backoff"
                state.blocked_until = max(state.blocked_until, now_mono + new_delay)
            elif status_code != 200:
                # Non-200 responses must never lower delay.
                if self.enabled:
                    target_delay = min(
                        ceiling, max(floor, clamped_latency / self.target_concurrency)
                    )
                    smoothed = (1.0 - self.smoothing) * prev_delay + self.smoothing * target_delay
                    new_delay = min(ceiling, max(prev_delay, smoothed, floor))
                    reason = "autothrottle_non200"
                else:
                    new_delay = max(prev_delay, floor)
                    reason = state.last_reason
            else:
                state.consecutive_backoff = 0
                if self.enabled:
                    target_delay = min(
                        ceiling, max(floor, clamped_latency / self.target_concurrency)
                    )
                    smoothed = (1.0 - self.smoothing) * prev_delay + self.smoothing * target_delay
                    new_delay = min(ceiling, max(floor, smoothed))
                    reason = (
                        "crawl_delay"
                        if state.crawl_delay is not None and state.crawl_delay > new_delay - 1e-9 and state.crawl_delay > self.min_delay
                        else "autothrottle"
                    )
                else:
                    new_delay = floor
                    reason = "polite"

            state.delay = new_delay
            state.last_reason = reason
            delay_changed = abs(new_delay - prev_delay) >= 0.001 or is_backoff_event

        if on_event is not None and delay_changed:
            emit_event(
                on_event,
                "host_delay",
                run_start_perf=run_start_perf,
                host=host_key,
                delay_s=round(new_delay, 6),
                reason=reason,
                status=status_code,
            )

        return new_delay, reason

    def snapshot_hosts(self) -> dict[str, dict[str, float | int | str]]:
        """Return a read-only snapshot of current per-host throttle telemetry."""
        with self._lock:
            return {
                host: {
                    "delay_s": round(st.delay, 4),
                    "ewma_latency_s": round(st.ewma_latency_s, 4),
                    "backoff_streak": st.consecutive_backoff,
                    "reason": st.last_reason,
                    "samples": st.samples,
                }
                for host, st in sorted(self._hosts.items())
            }


__all__ = [
    "BACKOFF_STATUS_CODES",
    "DEFAULT_MAX_DELAY",
    "DEFAULT_TARGET_CONCURRENCY",
    "AutoThrottleController",
    "normalize_throttle_host",
    "parse_retry_after",
]
