"""MinHash + LSH near-duplicate detection with union-find clustering.

Stages and parallel model
  1. signatures (map, CPU-bound, embarrassingly parallel): tokens -> 3-word
     shingles -> 64-bit shingle hashes -> 128 multiply-shift hash minima.
     Runs in worker processes over id partitions (static / cyclic / dynamic).
  2. LSH banding + candidate verification + union-find (coordinator only):
     32 bands x 4 rows; a pair is a near duplicate when the fraction of equal
     signature slots >= threshold. This is the serial fraction of the stage.
Signatures are deterministic (crc32 + fixed seeds; no Python ``hash``), so the
parallel result is identical to the serial one, not just similar.
"""

from __future__ import annotations

import os
import time
import zlib
from dataclasses import dataclass
from typing import Callable

import numpy as np

from analytics.corpus import tokenize
from analytics.shared import WorkerPool, imbalance, make_tasks, worker_texts

NUM_PERM = 128
BANDS = 32
ROWS = NUM_PERM // BANDS
SHINGLE = 3
DEFAULT_THRESHOLD = 0.7

_rng = np.random.default_rng(20261221)
_A = _rng.integers(1, 2**63, NUM_PERM, dtype=np.uint64) | np.uint64(1)
_B = _rng.integers(0, 2**63, NUM_PERM, dtype=np.uint64)
_M1, _M2, _M3 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F), np.uint64(0x165667B19E3779F9)
_EMPTY = np.full(NUM_PERM, 0xFFFFFFFF, dtype=np.uint32)


def shingle_hashes(text: str) -> np.ndarray:
    toks = tokenize(text)
    if not toks:
        return np.zeros(0, dtype=np.uint64)
    h = np.fromiter((zlib.crc32(t.encode()) for t in toks), dtype=np.uint64, count=len(toks))
    if h.size < SHINGLE:
        return np.unique(h)
    return np.unique((h[:-2] * _M1) ^ (h[1:-1] * _M2) ^ (h[2:] * _M3))


def signature(text: str) -> np.ndarray:
    s = shingle_hashes(text)
    if s.size == 0:
        return _EMPTY.copy()
    return ((_A[:, None] * s[None, :] + _B[:, None]) >> np.uint64(32)).min(axis=1).astype(np.uint32)


def signatures(get_text: Callable[[int], str], ids: np.ndarray) -> np.ndarray:
    out = np.empty((len(ids), NUM_PERM), dtype=np.uint32)
    for row, i in enumerate(ids.tolist()):
        out[row] = signature(get_text(i))
    return out


def _signature_task(ids: np.ndarray) -> tuple[int, float, np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    texts = worker_texts()
    sig = signatures(texts.__getitem__, ids)
    return os.getpid(), time.perf_counter() - t0, ids, sig


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


@dataclass
class DedupResult:
    clusters: list[list[int]]
    candidates: int
    signature_s: float = 0.0
    lsh_s: float = 0.0
    imbalance: float = 0.0


def cluster(sigs: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> tuple[list[list[int]], int]:
    n = sigs.shape[0]
    pairs: set[tuple[int, int]] = set()
    for band in range(BANDS):
        block = np.ascontiguousarray(sigs[:, band * ROWS : (band + 1) * ROWS])
        keys = block.view(np.dtype((np.void, block.dtype.itemsize * ROWS))).ravel()
        _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
        if counts.max(initial=0) < 2:
            continue
        order = np.argsort(inverse, kind="stable")
        bounds = np.cumsum(counts)
        for g in np.flatnonzero(counts > 1).tolist():
            members = order[bounds[g] - counts[g] : bounds[g]].tolist()
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    pairs.add((members[x], members[y]))
    uf = _UnionFind(n)
    for a, b in sorted(pairs):
        if np.count_nonzero(sigs[a] == sigs[b]) >= threshold * NUM_PERM:
            uf.union(a, b)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    return sorted(g for g in groups.values() if len(g) > 1), len(pairs)


def dedup_serial(texts: Callable[[int], str] | list[str], n: int, threshold: float = DEFAULT_THRESHOLD) -> DedupResult:
    get = texts.__getitem__ if not callable(texts) else texts
    t0 = time.perf_counter()
    sigs = signatures(get, np.arange(n))
    t1 = time.perf_counter()
    clusters, cand = cluster(sigs, threshold)
    return DedupResult(clusters, cand, t1 - t0, time.perf_counter() - t1)


def dedup_parallel(pool: WorkerPool, n: int, scheme: str, threshold: float = DEFAULT_THRESHOLD) -> DedupResult:
    t0 = time.perf_counter()
    sigs = np.empty((n, NUM_PERM), dtype=np.uint32)
    busy: dict[int, float] = {}
    for pid, secs, ids, sig in pool.executor.map(_signature_task, make_tasks(n, pool.workers, scheme)):
        sigs[ids] = sig  # coordinator owns the assembled matrix
        busy[pid] = busy.get(pid, 0.0) + secs
    t1 = time.perf_counter()
    clusters, cand = cluster(sigs, threshold)
    return DedupResult(clusters, cand, t1 - t0, time.perf_counter() - t1, imbalance(busy, pool.workers))
