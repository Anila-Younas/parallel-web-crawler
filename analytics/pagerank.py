"""PageRank by power iteration on an in-link CSR matrix, serial and parallel.

    x'[v] = (1-d)/N + d * ( sum_{u -> v} x[u] / outdeg[u]  +  D / N ),
    D = sum of x over dangling nodes (outdeg 0), d = 0.85,
    stop when ||x' - x||_1 < tol or after max_iter iterations.

Parallel model (row-block data parallelism, spawn processes, shared memory):
  * The coordinator puts indptr, indices, contrib = x / outdeg, two rank
    buffers, per-worker partial-L1 slots and a small control vector in
    SharedMemory. Each worker owns a fixed block of rows [lo, hi) and writes
    only x'[lo:hi] and its own partial slot (disjoint writes, no locks).
  * One iteration = coordinator computes contrib and D  ->  barrier A  ->
    workers compute their block and partial L1  ->  barrier B  ->
    coordinator reduces the partials (sum), swaps buffers, decides stop.
    Barrier A orders the coordinator's writes before the workers' reads;
    barrier B orders the workers' writes before the reduction. All p+1
    parties call every barrier the same number of times, so there is no
    deadlock; a worker exception aborts the barrier, which the coordinator
    reports as an error.
  * Partition "rows": equal row counts. "nnz": equal in-link counts (balances
    the skewed in-degree distribution).
Per-row sums use np.bincount over the same edges in the same order as the
serial code, so ranks match the serial result exactly (tested at 1e-9).
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, field
from multiprocessing.shared_memory import SharedMemory
from threading import BrokenBarrierError

import numpy as np

DAMPING = 0.85
TOL = 1e-10
MAX_ITER = 100
PARTITIONS = ("rows", "nnz")
_DANG, _STOP, _PARITY = 0, 1, 2


@dataclass
class Graph:
    n: int
    indptr: np.ndarray  # int64, n+1, in-link CSR rows
    indices: np.ndarray  # int32, source of each in-link
    outdeg: np.ndarray  # int64

    @classmethod
    def from_edges(cls, n: int, src: np.ndarray, dst: np.ndarray) -> "Graph":
        order = np.lexsort((src, dst))
        counts = np.bincount(dst, minlength=n)
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        return cls(n, indptr, src[order].astype(np.int32), np.bincount(src, minlength=n).astype(np.int64))


@dataclass
class PageRankResult:
    ranks: np.ndarray
    iterations: int
    l1: float
    wall_s: float = 0.0
    compute_s: float = 0.0  # mean per-worker compute time
    sync_s: float = 0.0  # mean per-worker barrier wait time
    coord_s: float = 0.0  # coordinator serial work (contrib, dangling, reduction)
    startup_s: float = 0.0
    imbalance: float = 0.0
    per_worker: list[dict[str, float]] = field(default_factory=list)


def pagerank_serial(g: Graph, d: float = DAMPING, tol: float = TOL, max_iter: int = MAX_ITER) -> PageRankResult:
    t0 = time.perf_counter()
    n = g.n
    inv = np.zeros(n)
    np.divide(1.0, g.outdeg, out=inv, where=g.outdeg > 0)
    dangling = g.outdeg == 0
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(g.indptr))
    x = np.full(n, 1.0 / n)
    base = (1.0 - d) / n
    err, it = float("inf"), 0
    while it < max_iter:
        contrib = x * inv
        dang = x[dangling].sum()
        s = np.bincount(rows, weights=contrib[g.indices], minlength=n)
        x_new = base + d * (s + dang / n)
        err = float(np.abs(x_new - x).sum())
        x = x_new
        it += 1
        if err < tol:
            break
    return PageRankResult(x, it, err, time.perf_counter() - t0)


def split_rows(g: Graph, p: int, how: str) -> list[tuple[int, int]]:
    if how == "rows":
        cuts = np.linspace(0, g.n, p + 1).round().astype(int)
    elif how == "nnz":
        targets = np.linspace(0, g.indptr[-1], p + 1)
        cuts = np.searchsorted(g.indptr, targets).astype(int)
        cuts[0], cuts[-1] = 0, g.n
        cuts = np.maximum.accumulate(cuts)
    else:
        raise ValueError(f"partition must be one of {PARTITIONS}")
    return [(int(cuts[i]), int(cuts[i + 1])) for i in range(p)]


def _shm_array(shm: SharedMemory, shape: tuple[int, ...], dtype: type) -> np.ndarray:
    return np.ndarray(shape, dtype=dtype, buffer=shm.buf)


def _worker(wid, lo, hi, n, nnz, d, names, barrier, results) -> None:
    shms = {k: SharedMemory(name=v, track=False) for k, v in names.items() if k != "p"}
    indptr = indices = contrib = xs = partial = ctrl = src = None
    try:
        indptr = _shm_array(shms["indptr"], (n + 1,), np.int64)
        indices = _shm_array(shms["indices"], (max(nnz, 1),), np.int32)
        contrib = _shm_array(shms["contrib"], (n,), np.float64)
        xs = _shm_array(shms["x"], (2, n), np.float64)
        partial = _shm_array(shms["partial"], (len_partial(names),), np.float64)
        ctrl = _shm_array(shms["ctrl"], (3,), np.float64)
        e0, e1 = int(indptr[lo]), int(indptr[hi])
        local_rows = np.repeat(np.arange(hi - lo, dtype=np.int64), np.diff(indptr[lo : hi + 1]))
        src = indices[e0:e1]
        base = (1.0 - d) / n
        compute = sync = 0.0
        iters = 0
        barrier.wait()  # ready
        while True:
            t = time.perf_counter()
            barrier.wait()  # A: contrib, D and parity published
            sync += time.perf_counter() - t
            if ctrl[_STOP]:
                break
            t = time.perf_counter()
            cur = int(ctrl[_PARITY])
            s = np.bincount(local_rows, weights=contrib[src], minlength=hi - lo)
            new = base + d * (s + ctrl[_DANG] / n)
            xs[1 - cur, lo:hi] = new
            partial[wid] = np.abs(new - xs[cur, lo:hi]).sum()
            compute += time.perf_counter() - t
            iters += 1
            t = time.perf_counter()
            barrier.wait()  # B: block and partial written
            sync += time.perf_counter() - t
        results.put({"wid": wid, "compute_s": compute, "sync_s": sync, "iters": iters, "rows": hi - lo, "nnz": e1 - e0})
    except BrokenBarrierError:
        pass
    except BaseException:
        barrier.abort()
        raise
    finally:
        indptr = indices = contrib = xs = partial = ctrl = src = None  # release views before close
        for s in shms.values():
            s.close()


def len_partial(names: dict[str, str]) -> int:
    return int(names["p"])


def pagerank_parallel(
    g: Graph, p: int, partition: str = "nnz", d: float = DAMPING, tol: float = TOL, max_iter: int = MAX_ITER
) -> PageRankResult:
    t_start = time.perf_counter()
    n, nnz = g.n, int(g.indptr[-1])
    ctx = mp.get_context("spawn")
    sizes = {
        "indptr": g.indptr.nbytes,
        "indices": max(g.indices.nbytes, 4),
        "contrib": 8 * n,
        "x": 16 * n,
        "partial": 8 * p,
        "ctrl": 24,
    }
    shms = {k: SharedMemory(create=True, size=v) for k, v in sizes.items()}
    procs: list = []
    try:
        _shm_array(shms["indptr"], (n + 1,), np.int64)[:] = g.indptr
        _shm_array(shms["indices"], (max(nnz, 1),), np.int32)[:nnz] = g.indices
        contrib = _shm_array(shms["contrib"], (n,), np.float64)
        xs = _shm_array(shms["x"], (2, n), np.float64)
        partial = _shm_array(shms["partial"], (p,), np.float64)
        ctrl = _shm_array(shms["ctrl"], (3,), np.float64)
        xs[0] = 1.0 / n
        ctrl[:] = 0.0
        inv = np.zeros(n)
        np.divide(1.0, g.outdeg, out=inv, where=g.outdeg > 0)
        dangling = g.outdeg == 0
        names = {k: s.name for k, s in shms.items()} | {"p": str(p)}
        barrier = ctx.Barrier(p + 1)
        results = ctx.Queue()
        for wid, (lo, hi) in enumerate(split_rows(g, p, partition)):
            proc = ctx.Process(target=_worker, args=(wid, lo, hi, n, nnz, d, names, barrier, results), daemon=True)
            proc.start()
            procs.append(proc)
        barrier.wait(timeout=120)  # every worker attached and ready
        t0 = time.perf_counter()
        startup = t0 - t_start
        coord = 0.0
        parity, it, err = 0, 0, float("inf")
        while True:
            tc = time.perf_counter()
            x = xs[parity]
            np.multiply(x, inv, out=contrib)
            ctrl[_DANG] = x[dangling].sum()
            ctrl[_PARITY] = parity
            coord += time.perf_counter() - tc
            barrier.wait()  # A
            barrier.wait()  # B
            tc = time.perf_counter()
            err = float(partial.sum())  # L1 reduction over worker partials
            parity ^= 1
            it += 1
            coord += time.perf_counter() - tc
            if err < tol or it >= max_iter:
                ctrl[_STOP] = 1.0
                barrier.wait()  # release workers into the stop check
                break
        wall = time.perf_counter() - t0
        ranks = xs[parity].copy()
        per = sorted((results.get(timeout=60) for _ in procs), key=lambda r: r["wid"])
        for proc in procs:
            proc.join(timeout=30)
        busy = [r["compute_s"] for r in per]
        mean_busy = sum(busy) / len(busy)
        return PageRankResult(
            ranks,
            it,
            err,
            wall,
            compute_s=mean_busy,
            sync_s=sum(r["sync_s"] for r in per) / len(per),
            coord_s=coord,
            startup_s=startup,
            imbalance=(max(busy) / mean_busy - 1.0) if mean_busy > 0 else 0.0,
            per_worker=per,
        )
    except BrokenBarrierError as exc:
        raise RuntimeError("a PageRank worker failed; barrier aborted") from exc
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        contrib = xs = partial = ctrl = x = None  # noqa: F841 - drop buffer views before close
        for s in shms.values():
            s.close()
            s.unlink()
