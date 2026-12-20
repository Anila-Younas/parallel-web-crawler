"""Distributed page ranking and re-crawl planning (Lab 9: divide-and-conquer, greedy).

sort      Order pages by score (high first, then id): Scatterv -> local sort ->
          Gatherv -> k-way merge at rank 0 (the merge is the serial bottleneck).
best      Highest-scoring page: Allreduce(MAX) for the score, Allreduce(MIN)
          over the ids that reach it, so ties always go to the smallest id.
schedule  One connection, pages with known quiet windows [start, finish):
          pick the most compatible re-crawls by earliest finish time. Ranks
          sort their windows; the greedy scan depends on the previous choice,
          so rank 0 does it alone.
config    The same settings sent to all ranks with Send/Recv and with Bcast.

Every answer is checked against a serial version at rank 0.
"""

from __future__ import annotations

import argparse
import heapq
import json

import numpy as np
from mpi4py import MPI

from hpc.mpi_common import ROOT, block_counts, gatherv, idle_barrier, scatterv, slowest


def merge_blocks(keys: np.ndarray, counts: np.ndarray) -> np.ndarray:
    ends = np.cumsum(counts)
    blocks = [keys[e - c : e].tolist() for c, e in zip(counts.tolist(), ends.tolist())]
    return np.fromiter(heapq.merge(*blocks), dtype=keys.dtype, count=keys.size)


def sort_pages(comm: MPI.Comm, keys: np.ndarray | None, n: int) -> tuple[np.ndarray | None, dict[str, float]]:
    counts, _ = block_counts(n, comm.size)
    t0 = MPI.Wtime()
    local = scatterv(comm, keys, counts, np.int64)
    t1 = MPI.Wtime()
    local.sort(kind="stable")
    t2 = MPI.Wtime()
    gathered = gatherv(comm, local, counts)
    t3 = MPI.Wtime()
    out = merge_blocks(gathered, counts) if comm.rank == ROOT else None
    return out, {"scatter_s": t1 - t0, "local_sort_s": t2 - t1, "gather_s": t3 - t2, "merge_s": MPI.Wtime() - t3}


def pack(scores: np.ndarray) -> np.ndarray:
    """One integer key per page that sorts by (score descending, id ascending)."""
    return (int(scores.max()) - scores) * scores.size + np.arange(scores.size, dtype=np.int64)


def best_page(comm: MPI.Comm, scores: np.ndarray | None, n: int) -> tuple[int, int]:
    counts, displs = block_counts(n, comm.size)
    local = scatterv(comm, scores, counts, np.int64)
    best = comm.allreduce(int(local.max()) if local.size else -1, op=MPI.MAX)
    hits = np.flatnonzero(local == best)
    mine = int(displs[comm.rank] + hits[0]) if hits.size else n
    return best, comm.allreduce(mine, op=MPI.MIN)


def greedy(windows: list[tuple[int, int, int]]) -> list[int]:
    chosen, free_at = [], -1
    for finish, start, page in windows:
        if start >= free_at:
            chosen.append(page)
            free_at = finish
    return chosen


def plan_recrawls(comm: MPI.Comm, windows: list[tuple[int, int, int]] | None) -> list[int] | None:
    parts = None
    if comm.rank == ROOT:
        counts, displs = block_counts(len(windows), comm.size)
        parts = [windows[d : d + c] for c, d in zip(counts.tolist(), displs.tolist())]
    local = sorted(comm.scatter(parts, root=ROOT))
    blocks = comm.gather(local, root=ROOT)
    return greedy(list(heapq.merge(*blocks))) if comm.rank == ROOT else None


def share_config(comm: MPI.Comm, config: dict | None, how: str) -> dict:
    if how == "bcast":
        return comm.bcast(config, root=ROOT)
    if comm.rank == ROOT:
        for dest in range(1, comm.size):
            comm.send(config, dest=dest, tag=7)
        return config
    status = MPI.Status()
    got = comm.recv(source=ROOT, tag=7, status=status)
    assert status.Get_source() == ROOT and status.Get_tag() == 7
    return got


def main() -> int:
    comm = MPI.COMM_WORLD
    ap = argparse.ArgumentParser(description="Distributed ranking and re-crawl plan.")
    ap.add_argument("--pages", type=int, default=100_000)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    n = args.pages
    rng = np.random.default_rng([440, n])
    scores = rng.integers(0, 1_000_000, n) if comm.rank == ROOT else None
    keys = pack(scores) if comm.rank == ROOT else None
    rows: list[dict] = []

    def report(variant: str, ok: bool, **extra) -> None:
        if comm.rank == ROOT:
            rows.append({"cmd": "plan", "variant": variant, "processes": comm.size, "ok": bool(ok), **extra})

    ts, tp, stages = [], [], []
    ok = True
    for _ in range(args.reps):
        if comm.rank == ROOT:
            t = MPI.Wtime()
            ref = np.sort(keys, kind="stable")
            ts.append(MPI.Wtime() - t)
        idle_barrier(comm)
        comm.Barrier()
        t = MPI.Wtime()
        out, stage = sort_pages(comm, keys, n)
        tp.append(slowest(comm, MPI.Wtime() - t))
        stages.append(stage)
        if comm.rank == ROOT:
            ok &= np.array_equal(out, ref)  # same order and same multiset
    if comm.rank == ROOT:
        mean = {k: round(float(np.mean([s[k] for s in stages])), 6) for k in stages[0]}
        a, b = float(np.mean(ts)), float(np.mean(tp))
        report("merge-sort", ok, pages=n, serial_s=round(a, 6), time_s=round(b, 6), speedup=round(a / b, 4),
               efficiency=round(a / b / comm.size, 4), **mean)

    best, page = best_page(comm, scores, n)
    if comm.rank == ROOT:
        report("best-page", best == int(scores.max()) and page == int(scores.argmax()), page=page, score=best)
        scores[[n // 3, n // 2, n - 1]] = 2_000_000  # forced tie
    _, tied = best_page(comm, scores, n)
    if comm.rank == ROOT:
        report("best-page-tie", tied == n // 3, page=tied)

    windows = None
    if comm.rank == ROOT:
        start = rng.integers(0, 86_400, 2_000)
        windows = [(int(s + d), int(s), i) for i, (s, d) in enumerate(zip(start, rng.integers(30, 900, start.size)))]
    chosen = plan_recrawls(comm, windows)
    if comm.rank == ROOT:
        report("recrawl-schedule", chosen == greedy(sorted(windows)), windows=len(windows), selected=len(chosen))

    config = {"delay": 0.1, "damping": 0.85, "tolerance": 1e-10, "max_bytes": 2_097_152}
    for how in ("send-recv", "bcast"):
        comm.Barrier()
        t = MPI.Wtime()
        got = share_config(comm, config if comm.rank == ROOT else None, how)
        dt = slowest(comm, MPI.Wtime() - t)
        same = comm.reduce(got == config, op=MPI.LAND, root=ROOT)
        report("config-" + how, same, **({"time_s": round(dt, 6)} if comm.rank == ROOT else {}))
    for row in rows:
        print(json.dumps(row), flush=True)
    good = all(r["ok"] for r in rows)
    return 0 if comm.bcast(good, root=ROOT) else 1


if __name__ == "__main__":
    raise SystemExit(main())
