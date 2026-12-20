"""Thread-safe event emitter for crawler observability, timelines, and live SSE streaming."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

EventDict = dict[str, Any]
EventCallback = Callable[[EventDict], None]


@dataclass(frozen=True, slots=True)
class CrawlEvent:
    """Immutable structured event emitted during a crawl run."""

    type: str
    ts: float
    rel_s: float
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> EventDict:
        payload: EventDict = {
            "type": self.type,
            "ts": self.ts,
            "rel_s": self.rel_s,
        }
        payload.update(self.data)
        return payload


class EventEmitter:
    """Thread-safe publish/subscribe emitter with optional bounded event history."""

    def __init__(self, *, max_history: int = 5000, start_perf: float | None = None) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[EventCallback] = []
        self._history: deque[EventDict] = deque(maxlen=max_history)
        self._start_perf = start_perf if start_perf is not None else time.perf_counter()

    @property
    def start_perf(self) -> float:
        return self._start_perf

    def subscribe(self, callback: EventCallback) -> None:
        """Register a listener callback receiving event dictionaries."""
        with self._lock:
            self._subscribers.append(callback)

    def unsubscribe(self, callback: EventCallback) -> None:
        """Remove a previously registered listener callback."""
        with self._lock:
            self._subscribers = [cb for cb in self._subscribers if cb is not callback]

    def history(self) -> list[EventDict]:
        """Return a snapshot list of recorded events."""
        with self._lock:
            return list(self._history)

    def emit(self, event_type: str, **data: Any) -> EventDict:
        """Emit an event safely across threads and notify all subscribers."""
        now_wall = time.time()
        rel_s = round(max(0.0, time.perf_counter() - self._start_perf), 6)
        event = CrawlEvent(type=event_type, ts=now_wall, rel_s=rel_s, data=dict(data))
        payload = event.to_dict()

        with self._lock:
            self._history.append(payload)
            callbacks = list(self._subscribers)

        for cb in callbacks:
            try:
                cb(payload)
            except Exception:
                # Listener errors must never crash crawler execution.
                pass
        return payload

    def __call__(self, event: EventDict) -> None:
        """Allow passing EventEmitter directly wherever EventCallback is expected."""
        with self._lock:
            self._history.append(dict(event))
            callbacks = list(self._subscribers)
        for cb in callbacks:
            try:
                cb(event)
            except Exception:
                pass


def emit_event(
    on_event: EventCallback | EventEmitter | None,
    event_type: str,
    *,
    run_start_perf: float | None = None,
    **data: Any,
) -> None:
    """Emit an event if on_event is provided; no-op when on_event is None."""
    if on_event is None:
        return
    if isinstance(on_event, EventEmitter):
        on_event.emit(event_type, **data)
        return
    rel_s = (
        round(max(0.0, time.perf_counter() - run_start_perf), 6)
        if run_start_perf is not None
        else 0.0
    )
    payload: EventDict = {"type": event_type, "ts": time.time(), "rel_s": rel_s}
    payload.update(data)
    try:
        on_event(payload)
    except Exception:
        pass
