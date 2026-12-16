"""Shared-memory corpus text, work partitioning, and the warm worker pool.

Ownership: the coordinator creates (and alone unlinks) every SharedMemory
block. Workers attach read-only, compute on the ids they are handed and
*return* results; they never write shared state or files.

Partitioning schemes (ids are 0..n-1, in crawl order):
  static  - p contiguous blocks, one task per worker (no scheduling overhead,
            but inherits any skew in the data order);
  cyclic  - worker w gets ids w, w+p, w+2p, ... (spreads skew, one task each);
  dynamic - many small contiguous chunks; idle workers pull the next one from
            the executor's queue (self-scheduling; more tasks = more IPC).
Imbalance lambda = max(busy) / mean(busy) - 1 over the p workers
(0 = perfect balance; workers that got no work count as busy = 0).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMES = ("static", "cyclic", "dynamic")


# ---------------------------------------------------------------------------
# Partitioning
# ---------------------------------------------------------------------------


def make_tasks(n: int, p: int, scheme: str, chunk: int | None = None) -> list[np.ndarray]:
    ids = np.arange(n, dtype=np.int64)
    if scheme == "static":
        return [a for a in np.array_split(ids, p) if a.size]
    if scheme == "cyclic":
        return [ids[w::p] for w in range(p) if ids[w::p].size]
    if scheme == "dynamic":
        size = chunk or max(8, n // (p * 16))
        return [ids[i : i + size] for i in range(0, n, size)]
    raise ValueError(f"unknown scheme {scheme!r}; choose from {SCHEMES}")


def imbalance(busy: Mapping[Any, float], p: int) -> float:
    values = list(busy.values()) + [0.0] * max(0, p - len(busy))
    mean = sum(values) / len(values) if values else 0.0
    return max(values) / mean - 1.0 if mean > 0 else 0.0


# ---------------------------------------------------------------------------
# Shared-memory texts: [n+1 int64 offsets][utf-8 blob]
# ---------------------------------------------------------------------------


class SharedTexts:
    """Owner side. ``name`` and ``n`` are all a worker needs to attach."""

    def __init__(self, texts: Sequence[str]) -> None:
        blobs = [t.encode("utf-8") for t in texts]
        self.n = len(blobs)
        offsets = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum([len(b) for b in blobs], out=offsets[1:])
        head = offsets.nbytes
        self.shm = SharedMemory(create=True, size=max(1, head + int(offsets[-1])))
        self.shm.buf[:head] = offsets.tobytes()
        self.shm.buf[head : head + int(offsets[-1])] = b"".join(blobs)
        self.name = self.shm.name
        self.view = TextView(self.shm, self.n)

    def close(self) -> None:
        self.view.release()
        self.shm.close()
        self.shm.unlink()


class TextView:
    def __init__(self, shm: SharedMemory, n: int) -> None:
        self._shm = shm
        self.n = n
        self.offsets = np.ndarray((n + 1,), dtype=np.int64, buffer=shm.buf)
        self._head = self.offsets.nbytes

    def __getitem__(self, i: int) -> str:
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return bytes(self._shm.buf[self._head + a : self._head + b]).decode("utf-8")

    def release(self) -> None:
        del self.offsets


def attach_texts(name: str, n: int) -> TextView:
    return TextView(SharedMemory(name=name, track=False), n)


# ---------------------------------------------------------------------------
# Worker pool (spawn; one per (corpus, p), warm before any timed region)
# ---------------------------------------------------------------------------

_TEXTS: TextView | None = None


def _init_worker(name: str | None, n: int) -> None:
    global _TEXTS
    _TEXTS = attach_texts(name, n) if name else None


def worker_texts() -> TextView:
    if _TEXTS is None:
        raise RuntimeError("worker was started without shared texts")
    return _TEXTS


def _warm(_: int) -> int:
    time.sleep(0.05)
    return os.getpid()


class WorkerPool:
    """ProcessPoolExecutor attached to the shared texts; ``startup_s`` covers
    spawning and warming every worker (reported, never inside a timed region)."""

    def __init__(self, workers: int, texts: SharedTexts | None) -> None:
        t0 = time.perf_counter()
        self.workers = workers
        self.executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(texts.name if texts else None, texts.n if texts else 0),
        )
        list(self.executor.map(_warm, range(workers)))
        self.startup_s = time.perf_counter() - t0

    def close(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "WorkerPool":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
