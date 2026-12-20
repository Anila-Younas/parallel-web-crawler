"""MapReduce inverted index with TF-IDF weights and cosine ``search(query, k)``.

  map    (workers): doc ids -> per-term postings (doc, tf), split into R
                    partitions by crc32(term) % R.
  shuffle (coordinator): partition r of every map output goes to reducer r.
  reduce (workers): merge postings per term, sort by doc id, df = #docs,
                    idf = ln(N / df), weight = (1 + ln tf) * idf, and a partial
                    sum of squared weights per doc.
  final reduction (coordinator): doc norm = sqrt(sum of reducer partials).
Every posting weight is computed by the same expression in serial and
parallel runs (bit-identical); doc norms are sums in a different order, so
they agree to rounding (checked at 1e-12 relative).
"""

from __future__ import annotations

import heapq
import math
import os
import time
import zlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from analytics.corpus import tokenize
from analytics.shared import WorkerPool, imbalance, make_tasks, worker_texts

Postings = dict[str, list[tuple[int, int]]]


def map_docs(get_text: Callable[[int], str], ids: np.ndarray, r: int) -> list[Postings]:
    parts: list[Postings] = [{} for _ in range(r)]
    for d in ids.tolist():
        for term, tf in Counter(tokenize(get_text(d))).items():
            part = parts[zlib.crc32(term.encode()) % r] if r > 1 else parts[0]
            part.setdefault(term, []).append((d, tf))
    return parts


def reduce_partition(chunks: Sequence[Postings], n_docs: int) -> tuple[dict[str, tuple[float, np.ndarray, np.ndarray]], np.ndarray]:
    merged: Postings = {}
    for chunk in chunks:
        for term, post in chunk.items():
            merged.setdefault(term, []).extend(post)
    index: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
    sq = np.zeros(n_docs, dtype=np.float64)
    for term, post in merged.items():
        post.sort()
        arr = np.array(post, dtype=np.int64)
        docs, tf = arr[:, 0], arr[:, 1].astype(np.float64)
        idf = math.log(n_docs / len(post))
        w = (1.0 + np.log(tf)) * idf
        sq[docs] += w * w  # docs are unique within one term's postings
        index[term] = (idf, docs, w)
    return index, sq


def _map_task(ids: np.ndarray, r: int) -> tuple[int, float, list[Postings]]:
    t0 = time.perf_counter()
    parts = map_docs(worker_texts().__getitem__, ids, r)
    return os.getpid(), time.perf_counter() - t0, parts


def _reduce_task(chunks: Sequence[Postings], n_docs: int):
    t0 = time.perf_counter()
    index, sq = reduce_partition(chunks, n_docs)
    return os.getpid(), time.perf_counter() - t0, index, sq


@dataclass
class InvertedIndex:
    n_docs: int
    terms: dict[str, tuple[float, np.ndarray, np.ndarray]]
    norms: np.ndarray
    map_s: float = 0.0
    reduce_s: float = 0.0
    imbalance: float = 0.0
    stats: dict[str, float] = field(default_factory=dict)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Top-k documents by cosine similarity; ties broken by smaller doc id."""
        scores = np.zeros(self.n_docs, dtype=np.float64)
        qsq = 0.0
        for term, tf in sorted(Counter(tokenize(query)).items()):
            entry = self.terms.get(term)
            if entry is None:
                continue
            idf, docs, w = entry
            wq = (1.0 + math.log(tf)) * idf
            qsq += wq * wq
            scores[docs] += wq * w
        hits = np.flatnonzero(scores)
        if qsq == 0.0 or hits.size == 0:
            return []
        cos = scores[hits] / (self.norms[hits] * math.sqrt(qsq))
        best = heapq.nsmallest(k, zip((-cos).tolist(), hits.tolist()))
        return [(d, -s) for s, d in best]


def build_serial(texts: Callable[[int], str] | list[str], n: int) -> InvertedIndex:
    get = texts if callable(texts) else texts.__getitem__
    t0 = time.perf_counter()
    parts = map_docs(get, np.arange(n), 1)
    t1 = time.perf_counter()
    terms, sq = reduce_partition(parts, n)
    return InvertedIndex(n, terms, np.sqrt(sq), t1 - t0, time.perf_counter() - t1)


def build_parallel(pool: WorkerPool, n: int, scheme: str) -> InvertedIndex:
    r = pool.workers
    busy: dict[int, float] = {}
    t0 = time.perf_counter()
    tasks = make_tasks(n, pool.workers, scheme)
    map_out = list(pool.executor.map(_map_task, tasks, [r] * len(tasks)))
    for pid, secs, _ in map_out:
        busy[pid] = busy.get(pid, 0.0) + secs
    t1 = time.perf_counter()
    futures = [
        pool.executor.submit(_reduce_task, [parts[j] for _, _, parts in map_out], n) for j in range(r)
    ]
    terms: dict[str, tuple[float, np.ndarray, np.ndarray]] = {}
    sq = np.zeros(n, dtype=np.float64)
    for fut in futures:  # fixed order, so the float reduction is reproducible
        pid, secs, index, part_sq = fut.result()
        busy[pid] = busy.get(pid, 0.0) + secs
        terms.update(index)  # term sets of different partitions are disjoint
        sq += part_sq
    return InvertedIndex(n, terms, np.sqrt(sq), t1 - t0, time.perf_counter() - t1, imbalance(busy, pool.workers))


def compare_indexes(a: InvertedIndex, b: InvertedIndex, rel_tol: float = 1e-12) -> list[str]:
    problems = []
    if a.terms.keys() != b.terms.keys():
        problems.append(f"term sets differ ({len(a.terms)} vs {len(b.terms)})")
    for term in sorted(a.terms.keys() & b.terms.keys()):
        ia, da, wa = a.terms[term]
        ib, db, wb = b.terms[term]
        if ia != ib or not np.array_equal(da, db) or not np.array_equal(wa, wb):
            problems.append(f"postings differ for {term!r}")
            break
    if not np.allclose(a.norms, b.norms, rtol=rel_tol, atol=0.0):
        problems.append("doc norms differ beyond tolerance")
    return problems


def same_results(a: list[tuple[int, float]], b: list[tuple[int, float]], rel_tol: float = 1e-12) -> bool:
    """Search results agree: same doc ids in the same order, scores equal to rounding."""
    return [d for d, _ in a] == [d for d, _ in b] and all(
        math.isclose(x, y, rel_tol=rel_tol, abs_tol=0.0) for (_, x), (_, y) in zip(a, b)
    )
