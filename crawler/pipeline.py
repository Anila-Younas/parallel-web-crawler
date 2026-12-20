"""Hybrid fetch -> parse pipeline: I/O-bound fetcher threads feeding a CPU parse pool.

Stage model (``--parse-mode``):

    inline   fetch + parse in the same ThreadPoolExecutor worker (original design;
             parsing holds the GIL, so it serializes across fetcher threads).
    thread   fetcher threads -> bounded queue -> dispatcher -> ThreadPoolExecutor
             of ``parse_workers`` threads. Same GIL limit as inline on a GIL build;
             on a free-threaded build the parse threads run truly in parallel.
    process  fetcher threads -> bounded queue -> dispatcher -> ONE warm
             ProcessPoolExecutor (spawn) of ``parse_workers`` processes, created
             once per crawl run and reused for every page. Each process has its
             own GIL; the price is pickling raw bytes in and the extracted
             record out (IPC).

Pool start-up ("cold" vs "warm"): by default the pipeline starts and warms its
own parse pool, so start-up is part of the crawl and is reported as
``pool_startup_ms``. A caller can instead start one with ``start_parse_pool``
and pass it as ``parse_pool=``; the pipeline then uses it without starting or
stopping it, and the caller shuts it down. Only one crawl may use such a pool
at a time, and a pool that broke during a crawl must not be reused.

Ownership and synchronization (who touches what):

* Fetcher threads own only their thread-local requests.Session. They put an
  immutable ``FetchedPage`` on ``self._queue`` (``queue.Queue(maxsize=Q)``) and
  block when it is full: that is the backpressure that stops fetching from
  racing ahead of parsing and holding unbounded raw HTML in memory.
* The dispatcher thread is the only consumer of ``self._queue`` and the only
  caller of ``parse_pool.submit``. ``self._slots`` (a BoundedSemaphore of size
  ``parse_workers``) caps parse jobs in flight, so waiting happens in our
  measurable queue rather than inside the executor's private queue.
* Pool completion callbacks release a slot, build the immutable
  ``CrawlResult`` and resolve the per-URL ``Future`` handed to the coordinator.
* The coordinator (crawl_entries_parallel) still owns visited, the frontier
  and all output; it only ever sees completed ``Future[CrawlResult]`` objects,
  exactly as with a plain ThreadPoolExecutor.

Deadlock freedom: every blocking call in pipeline threads (``queue.put``,
``queue.get``, ``slots.acquire``) uses a short timeout and re-checks
``self._stop``; completion callbacks never block on a bounded resource; the
slot is released in ``finally``. Failure handling: if the process pool breaks
(a worker dies), the pool is marked broken, an event is emitted, and every
affected or later page is parsed inline (degraded but complete); a parse
exception is delivered to the coordinator through the Future exactly as the
inline path would raise it.
"""

from __future__ import annotations

import multiprocessing
import os
import queue
import threading
import time
from concurrent.futures import CancelledError, Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from crawler.common import (
    CrawlResult,
    ExtractedPageData,
    FetchedPage,
    UrlEntry,
    extract_full_page_data,
)
from crawler.events import EventCallback, EventEmitter, emit_event
from crawler.common import assemble_page_data
from crawler.router import RouterConfig, choose_route
from crawler.intrapage import FragmentJob, FragmentOutput, decode_html, merge_parts, parse_fragment, split_html

PARSE_MODES: tuple[str, ...] = ("inline", "thread", "process")
DEFAULT_PARSE_MODE = "inline"
DEFAULT_PARSE_QUEUE_SIZE = 32
_POLL_S = 0.05


@dataclass(frozen=True, slots=True)
class ParseJob:
    """What crosses the process boundary: the bytes and the base URL, nothing else."""

    raw_bytes: bytes
    base_url: str


@dataclass(frozen=True, slots=True)
class ParseOutput:
    extracted: ExtractedPageData
    parse_ms: float
    worker: str


# Test-only fault injection: a pool worker whose job URL contains this
# substring terminates abruptly (simulates a crashed worker process).
CRASH_ENV = "CRAWLER_TEST_CRASH_PARSE_ON"


def parse_job(job: ParseJob) -> ParseOutput:
    """Module-level (picklable) parse task executed in a pool worker."""
    crash_on = os.environ.get(CRASH_ENV)
    if crash_on and crash_on in job.base_url and multiprocessing.parent_process() is not None:
        os._exit(17)
    t0 = time.perf_counter()
    extracted = extract_full_page_data(job.raw_bytes, base_url=job.base_url)
    parse_ms = (time.perf_counter() - t0) * 1000.0
    return ParseOutput(
        extracted=extracted,
        parse_ms=parse_ms,
        worker=f"pid{os.getpid()}/{threading.current_thread().name}",
    )


def warm_parse_worker(_: int = 0) -> int:
    """Force imports (bs4, lxml, crawler.common) in a fresh worker; return its pid."""
    extract_full_page_data(b"<html><head><title>w</title></head><body><a href='/'>x</a></body></html>")
    time.sleep(0.05)  # keep this worker busy so sibling warm-ups land on other processes
    return os.getpid()


def start_parse_pool(parse_mode: str, parse_workers: int) -> tuple[Executor, float]:
    """Create a parse pool and warm every worker; return (pool, start-up ms).

    The caller owns the returned pool and must shut it down. Passing it to
    ``ParsePipeline(parse_pool=...)`` lets a benchmark start the pool before its
    timed region ("warm" start); the pipeline then neither starts nor stops it.
    """
    if parse_mode not in ("thread", "process"):
        raise ValueError(f"parse pool needs parse_mode thread|process, got {parse_mode!r}")
    if parse_workers < 1:
        raise ValueError("parse_workers must be >= 1")
    t0 = time.perf_counter()
    pool: Executor
    if parse_mode == "process":
        pool = ProcessPoolExecutor(max_workers=parse_workers, mp_context=multiprocessing.get_context("spawn"))
    else:
        pool = ThreadPoolExecutor(max_workers=parse_workers, thread_name_prefix="parse")
    try:
        warm = [pool.submit(warm_parse_worker, i) for i in range(parse_workers)]
        for f in warm:
            f.result()
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    return pool, (time.perf_counter() - t0) * 1000.0


def _pool_kind_and_size(pool: Executor) -> tuple[str, int]:
    kind = "process" if isinstance(pool, ProcessPoolExecutor) else "thread"
    return kind, int(getattr(pool, "_max_workers", 0))


@dataclass
class _Item:
    fetched: FetchedPage
    outer: Future
    t_enqueued: float
    route: str = ""


class ParsePipeline:
    """Fetch-thread pool + bounded queue + parse pool, exposing ``submit(entry) -> Future``."""

    def __init__(
        self,
        *,
        fetch_workers: int,
        parse_mode: str,
        parse_workers: int,
        queue_size: int,
        fetch_fn: Callable[[UrlEntry], CrawlResult | FetchedPage],
        finish_fn: Callable[..., CrawlResult],
        needs_followup: Callable[[ExtractedPageData], bool],
        on_event: EventCallback | EventEmitter | None = None,
        run_start_perf: float | None = None,
        split_min_bytes: int = 0,
        split_max_chunks: int | None = None,
        parse_pool: Executor | None = None,
        router: RouterConfig | None = None,
    ) -> None:
        if split_min_bytes < 0:
            raise ValueError("split_min_bytes must be >= 0 (0 disables intra-page splitting)")
        if parse_mode not in ("thread", "process"):
            raise ValueError(f"ParsePipeline needs parse_mode thread|process, got {parse_mode!r}")
        if parse_workers < 1:
            raise ValueError("parse_workers must be >= 1")
        if queue_size < 1:
            raise ValueError("parse queue size must be >= 1")
        if parse_pool is not None:
            kind, size = _pool_kind_and_size(parse_pool)
            if kind != parse_mode or size != parse_workers:
                raise ValueError(
                    f"parse_pool is a {kind} pool with {size} workers; "
                    f"expected {parse_mode} with {parse_workers}"
                )
        self.parse_mode = parse_mode
        self.parse_workers = parse_workers
        self.queue_size = queue_size
        self._fetch_fn = fetch_fn
        self._finish_fn = finish_fn
        self._needs_followup = needs_followup
        self._on_event = on_event
        self._run_start_perf = run_start_perf

        self._stop = threading.Event()
        self._queue: queue.Queue[_Item] = queue.Queue(maxsize=queue_size)
        self._slots = threading.BoundedSemaphore(parse_workers)
        self._broken_lock = threading.Lock()
        self._broken: str | None = None
        self._stats_lock = threading.Lock()
        self._in_flight = 0
        self._parsed = 0
        self._fallback_parsed = 0
        self.pool_startup_ms = 0.0
        self.split_min_bytes = split_min_bytes
        self.split_max_chunks = split_max_chunks or parse_workers
        self._split_pages = 0
        self._split_chunks = 0
        self._split_scan_ms = 0.0

        # A pool passed in is owned by the caller: started (and warmed) before us,
        # and shut down by the caller. Otherwise the pipeline starts and owns it,
        # and its start-up time is part of the crawl ("cold" start).
        self.router = router if router is not None and router.mode != "off" else None
        self._route_counts: dict[str, int] = {}
        self._put_blocked_ms = 0.0  # total time fetch threads waited on a full queue
        self._max_queue_depth = 0
        self.pool_prestarted = parse_pool is not None
        self._fetch_pool = ThreadPoolExecutor(max_workers=fetch_workers, thread_name_prefix="fetch")
        if parse_pool is not None:
            self._parse_pool: Executor = parse_pool
        else:
            try:
                self._parse_pool, self.pool_startup_ms = start_parse_pool(parse_mode, parse_workers)
            except BaseException:
                self._fetch_pool.shutdown(wait=False, cancel_futures=True)
                raise
        emit_event(
            on_event,
            "parse_pool_ready",
            run_start_perf=run_start_perf,
            parse_mode=parse_mode,
            parse_workers=parse_workers,
            queue_size=queue_size,
            prestarted=self.pool_prestarted,
            startup_ms=round(self.pool_startup_ms, 3),
        )
        self._dispatcher = threading.Thread(target=self._dispatch_loop, name="parse-dispatcher", daemon=True)
        self._dispatcher.start()

    # -- coordinator-facing API ------------------------------------------------

    def submit(self, entry: UrlEntry) -> Future:
        outer: Future = Future()
        self._fetch_pool.submit(self._fetch_task, entry, outer)
        return outer

    def submit_chunk(self, chunk: Sequence[tuple[int, UrlEntry]]) -> Future:
        """Static-chunk schedule: one fetch thread fetches the whole chunk in order."""
        outer: Future = Future()

        def _run() -> None:
            futures: list[tuple[int, Future]] = []
            try:
                for idx, entry in chunk:
                    inner: Future = Future()
                    self._fetch_task(entry, inner)
                    futures.append((idx, inner))
            except BaseException as exc:  # pragma: no cover - defensive
                outer.set_exception(exc)
                return
            outer.set_result(futures)

        self._fetch_pool.submit(_run)
        return outer

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "parse_mode": self.parse_mode,
                "parse_workers": self.parse_workers,
                "parse_queue_depth": self._queue.qsize(),
                "parse_queue_size": self.queue_size,
                "parse_in_flight": self._in_flight,
                "parsed": self._parsed,
                "fallback_parsed": self._fallback_parsed,
                "pool_broken": self._broken,
                "pool_startup_ms": round(self.pool_startup_ms, 3),
                "pool_prestarted": self.pool_prestarted,
                "route_counts": dict(self._route_counts),
                "put_blocked_ms": round(self._put_blocked_ms, 3),
                "max_queue_depth": self._max_queue_depth,
                "split_pages": self._split_pages,
                "split_chunks": self._split_chunks,
                "split_scan_ms": round(self._split_scan_ms, 3),
            }

    def close(self, *, cancel: bool = False) -> None:
        self._stop.set()
        self._dispatcher.join(timeout=5)
        self._shutdown_pools(cancel=cancel)

    def __enter__(self) -> ParsePipeline:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(cancel=exc_type is not None)

    # -- stage 1: fetch (runs in fetcher threads) ---------------------------------

    def _fetch_task(self, entry: UrlEntry, outer: Future) -> None:
        try:
            outcome = self._fetch_fn(entry)
        except BaseException as exc:
            outer.set_exception(exc)
            return
        if isinstance(outcome, CrawlResult):
            outer.set_result(outcome)
            return
        item = _Item(fetched=outcome, outer=outer, t_enqueued=time.perf_counter())
        if self.router is not None:
            # Routing is a pure function of this page's bytes: no shared state.
            # Any error must reach the coordinator's Future, or it would wait forever.
            try:
                item.route = choose_route(outcome.raw_bytes, outcome.mime_type, self.router)
            except BaseException as exc:
                outer.set_exception(exc)
                return
            with self._stats_lock:
                self._route_counts[item.route] = self._route_counts.get(item.route, 0) + 1
            if item.route in ("inline", "render"):
                self._parse_inline(item, 0.0, count_fallback=False, worker_prefix="routed")
                return
        t_put = time.perf_counter()
        while True:
            if self._stop.is_set():
                outer.set_exception(CancelledError("pipeline closed before parse"))
                return
            try:
                self._queue.put(item, timeout=_POLL_S)  # blocks when full: backpressure
                blocked_ms = (time.perf_counter() - t_put) * 1000.0
                with self._stats_lock:
                    self._put_blocked_ms += blocked_ms
                    self._max_queue_depth = max(self._max_queue_depth, self._queue.qsize())
                return
            except queue.Full:
                continue

    # -- stage 2: dispatch (single dispatcher thread) -----------------------------

    def _dispatch_loop(self) -> None:
        while not self._stop.is_set():
            if not self._slots.acquire(timeout=_POLL_S):
                continue
            try:
                item = self._queue.get(timeout=_POLL_S)
            except queue.Empty:
                self._slots.release()
                continue
            queue_wait_ms = (time.perf_counter() - item.t_enqueued) * 1000.0
            if self._broken is not None:
                self._slots.release()
                self._parse_inline(item, queue_wait_ms)
                continue
            if item.route == "split" or (
                not item.route and self.split_min_bytes and len(item.fetched.raw_bytes) >= self.split_min_bytes
            ):
                if self._submit_split(item, queue_wait_ms):
                    if not item.route:
                        item.route = "split"
                    continue
                item.route = "pool"  # no usable cut points: whole page
            if not item.route:
                item.route = "pool"
            job = ParseJob(raw_bytes=item.fetched.raw_bytes, base_url=item.fetched.final_url)
            t_submit = time.perf_counter()
            try:
                fut = self._parse_pool.submit(parse_job, job)
            except (BrokenProcessPool, RuntimeError) as exc:
                self._slots.release()
                self._mark_broken(exc)
                self._parse_inline(item, queue_wait_ms)
                continue
            with self._stats_lock:
                self._in_flight += 1
            fut.add_done_callback(
                lambda f, item=item, qw=queue_wait_ms, ts=t_submit: self._on_parsed(f, item, qw, ts)
            )

    # -- stage 3: completion (pool callback thread) -------------------------------

    def _on_parsed(self, fut: Future, item: _Item, queue_wait_ms: float, t_submit: float) -> None:
        try:
            with self._stats_lock:
                self._in_flight -= 1
            self._slots.release()
            try:
                out: ParseOutput = fut.result()
            except BrokenProcessPool as exc:
                self._mark_broken(exc)
                # Re-parse on a fetcher thread; never do CPU work in the pool's
                # management thread or block it on a bounded resource.
                self._fetch_pool.submit(self._parse_inline, item, queue_wait_ms)
                return
            except CancelledError as exc:
                item.outer.set_exception(exc)
                return
            except BaseException as exc:
                item.outer.set_exception(exc)
                return
            ipc_ms = max(0.0, (time.perf_counter() - t_submit) * 1000.0 - out.parse_ms)
            with self._stats_lock:
                self._parsed += 1
            self._complete(item, out.extracted, out.parse_ms, queue_wait_ms, ipc_ms, out.worker)
        except BaseException as exc:  # pragma: no cover - never let a callback die silently
            if not item.outer.done():
                item.outer.set_exception(exc)

    # -- intra-page divide and conquer (crawler/intrapage.py) -------------------

    def _submit_split(self, item: _Item, queue_wait_ms: float) -> bool:
        """Divide a large page into fragments, one parse task each, holding the
        page's single slot until every fragment is back. False = not split."""
        t0 = time.perf_counter()
        html = decode_html(item.fetched.raw_bytes)
        chunks = split_html(html, self.split_max_chunks) if html is not None else None
        with self._stats_lock:
            self._split_scan_ms += (time.perf_counter() - t0) * 1000.0
        if not chunks:
            return False
        t_submit = time.perf_counter()
        futures: list[Future] = []
        try:
            for chunk in chunks:
                futures.append(self._parse_pool.submit(parse_fragment, FragmentJob(chunk, item.fetched.final_url)))
        except (BrokenProcessPool, RuntimeError) as exc:
            for fut in futures:
                fut.cancel()
            self._slots.release()
            self._mark_broken(exc)
            self._parse_inline(item, queue_wait_ms)
            return True
        with self._stats_lock:
            self._in_flight += 1
            self._split_pages += 1
            self._split_chunks += len(futures)
        remaining = [len(futures)]
        lock = threading.Lock()

        def _one_done(_: Future) -> None:
            with lock:
                remaining[0] -= 1
                if remaining[0]:
                    return
            self._on_split_parsed(futures, item, queue_wait_ms, t_submit)

        for fut in futures:
            fut.add_done_callback(_one_done)
        return True

    def _on_split_parsed(self, futures: list[Future], item: _Item, queue_wait_ms: float, t_submit: float) -> None:
        try:
            with self._stats_lock:
                self._in_flight -= 1
            self._slots.release()
            try:
                outs: list[FragmentOutput] = [f.result() for f in futures]
            except BrokenProcessPool as exc:
                self._mark_broken(exc)
                self._fetch_pool.submit(self._parse_inline, item, queue_wait_ms)
                return
            except BaseException as exc:
                item.outer.set_exception(exc)
                return
            merged = merge_parts([o.parts for o in outs])
            if merged is None:  # too little text to trust the merge: parse whole
                self._fetch_pool.submit(self._parse_inline, item, queue_wait_ms, False)
                return
            elapsed_ms = (time.perf_counter() - t_submit) * 1000.0
            parse_ms = sum(o.parse_ms for o in outs)  # CPU time over all fragments
            ipc_ms = max(0.0, elapsed_ms - max(o.parse_ms for o in outs))
            with self._stats_lock:
                self._parsed += 1
            self._complete(
                item, assemble_page_data(merged), parse_ms, queue_wait_ms, ipc_ms, f"split{len(outs)}/{outs[0].worker}"
            )
        except BaseException as exc:  # pragma: no cover - never let a callback die silently
            if not item.outer.done():
                item.outer.set_exception(exc)

    def _parse_inline(
        self, item: _Item, queue_wait_ms: float, count_fallback: bool = True, worker_prefix: str = "fallback"
    ) -> None:
        try:
            t0 = time.perf_counter()
            extracted = extract_full_page_data(item.fetched.raw_bytes, base_url=item.fetched.final_url)
            parse_ms = (time.perf_counter() - t0) * 1000.0
        except BaseException as exc:
            item.outer.set_exception(exc)
            return
        with self._stats_lock:
            if count_fallback:
                self._fallback_parsed += 1
            else:
                self._parsed += 1
        self._complete(item, extracted, parse_ms, queue_wait_ms, 0.0, f"{worker_prefix}/{threading.current_thread().name}")

    def _complete(
        self,
        item: _Item,
        extracted: ExtractedPageData,
        parse_ms: float,
        queue_wait_ms: float,
        ipc_ms: float,
        parse_worker: str,
    ) -> None:
        kwargs = {
            "queue_wait_ms": queue_wait_ms,
            "ipc_ms": ipc_ms,
            "parse_worker": parse_worker,
            "route": item.route,
        }
        if self._needs_followup(extracted):
            # Rendering needs a per-thread browser: run it on a fetcher thread.
            def _followup() -> None:
                try:
                    item.outer.set_result(self._finish_fn(item.fetched, extracted, parse_ms, **kwargs))
                except BaseException as exc:
                    item.outer.set_exception(exc)

            try:
                self._fetch_pool.submit(_followup)
            except RuntimeError as exc:  # pool already shut down
                item.outer.set_exception(exc)
            return
        try:
            item.outer.set_result(self._finish_fn(item.fetched, extracted, parse_ms, **kwargs))
        except BaseException as exc:
            item.outer.set_exception(exc)

    # -- failure / shutdown -------------------------------------------------------

    def _mark_broken(self, exc: BaseException) -> None:
        with self._broken_lock:
            if self._broken is not None:
                return
            self._broken = f"{type(exc).__name__}: {exc}"
        emit_event(
            self._on_event,
            "parse_pool_failed",
            run_start_perf=self._run_start_perf,
            parse_mode=self.parse_mode,
            error=self._broken,
            action="falling back to inline parsing",
        )

    def _shutdown_pools(self, *, cancel: bool) -> None:
        self._fetch_pool.shutdown(wait=not cancel, cancel_futures=cancel)
        if not self.pool_prestarted:
            self._parse_pool.shutdown(wait=not cancel, cancel_futures=cancel)
