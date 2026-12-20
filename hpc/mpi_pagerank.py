"""Distributed PageRank: row-block matrix-vector product with MPI (Labs 7 and 8).

Each iteration is y = A x on a sparse matrix whose rows are split over ranks:

    Bcast       problem size, damping, tolerance, x0 and the inverse out-degrees
    Scatterv    in-link rows (blocks of similar edge count, so sizes differ)
    Allgatherv  every rank gets the whole new x (needed as input to its rows)
    Allreduce   L1 change (MPI_SUM) and stop decision, identical on all ranks
    Gatherv     final ranks at rank 0; Reduce(MAX) gives the parallel time
    Barrier     lines ranks up before the clock starts

No rank touches another rank's memory. Rank 0 checks the result against
analytics.pagerank.pagerank_serial. --weak grows the graph with P.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from mpi4py import MPI

from analytics.corpus import generate_graph
from analytics.pagerank import DAMPING, MAX_ITER, TOL, Graph, pagerank_serial, split_rows
from hpc.mpi_common import ROOT, Clock, gatherv, idle_barrier, scatterv, slowest


def distributed_pagerank(comm: MPI.Comm, g: Graph | None, partition: str = "nnz"):
    """Returns (ranks at root or None, iterations, l1, clock of this rank)."""
    clock = Clock()
    clock.communicating()
    n = comm.bcast(g.n if comm.rank == ROOT else None, root=ROOT)
    bounds = comm.bcast(split_rows(g, comm.size, partition) if comm.rank == ROOT else None, root=ROOT)
    rows = np.array([hi - lo for lo, hi in bounds], dtype=np.int64)
    edges = np.empty(comm.size, dtype=np.int64)
    if comm.rank == ROOT:
        edges[:] = [g.indptr[hi] - g.indptr[lo] for lo, hi in bounds]
    comm.Bcast(edges, root=ROOT)
    degree = scatterv(comm, np.diff(g.indptr).astype(np.int64) if comm.rank == ROOT else None, rows, np.int64)
    src = scatterv(comm, g.indices if comm.rank == ROOT else None, edges, np.int32)
    inv = np.zeros(n)
    if comm.rank == ROOT:
        np.divide(1.0, g.outdeg, out=inv, where=g.outdeg > 0)
    comm.Bcast(inv, root=ROOT)
    clock.computing()

    lo, hi = bounds[comm.rank]
    local_rows = np.repeat(np.arange(hi - lo, dtype=np.int64), degree)
    dangling = inv == 0
    displs = np.concatenate(([0], np.cumsum(rows[:-1])))
    x = np.full(n, 1.0 / n)
    l1, it = float("inf"), 0
    while it < MAX_ITER and l1 >= TOL:
        contrib = x * inv
        new = np.bincount(local_rows, weights=contrib[src], minlength=hi - lo)
        new = (1.0 - DAMPING) / n + DAMPING * (new + x[dangling].sum() / n)
        local_l1 = float(np.abs(new - x[lo:hi]).sum())
        clock.communicating()
        comm.Allgatherv([new, MPI.DOUBLE], [x, rows, displs, MPI.DOUBLE])
        l1 = comm.allreduce(local_l1, op=MPI.SUM)
        clock.computing()
        it += 1
    clock.communicating()
    ranks = gatherv(comm, x[lo:hi].copy(), rows)
    clock.computing()
    return ranks, it, l1, clock


def main() -> int:
    comm = MPI.COMM_WORLD
    ap = argparse.ArgumentParser(description="Distributed PageRank.")
    ap.add_argument("--nodes", type=int, default=200_000)
    ap.add_argument("--weak", action="store_true", help="weak scaling: --nodes is per process")
    ap.add_argument("--partition", choices=("rows", "nnz"), default="nnz")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    g = None
    if comm.rank == ROOT:
        n = args.nodes * (comm.size if args.weak else 1)
        g = Graph.from_edges(n, *generate_graph(n))
    times, shares, serial, worst, it, its = [], [], [], 0.0, 0, 0
    for _ in range(args.reps):
        if comm.rank == ROOT:
            ref = pagerank_serial(g)
            serial.append(ref.wall_s)
        idle_barrier(comm)
        comm.Barrier()
        ranks, it, _, clock = distributed_pagerank(comm, g, args.partition)
        total = clock.total
        times.append(slowest(comm, total))
        shares.append(comm.reduce(clock.comm_s / total, op=MPI.SUM, root=ROOT))
        if comm.rank == ROOT:
            worst, its = max(worst, float(np.abs(ranks - ref.ranks).max())), ref.iterations
    ok = True
    if comm.rank == ROOT:
        ok = worst < 1e-9 and it == its
        ts, tp = float(np.mean(serial)), float(np.mean(times))
        print(json.dumps({
            "cmd": "pagerank", "variant": "weak" if args.weak else "strong", "processes": comm.size, "nodes": g.n,
            "edges": int(g.indptr[-1]), "iterations": it, "serial_s": round(ts, 6), "time_s": round(tp, 6),
            "time_std_s": round(float(np.std(times, ddof=1)) if args.reps > 1 else 0.0, 6),
            "comm_share": round(float(np.mean(shares)) / comm.size, 4), "speedup": round(ts / tp, 4),
            "efficiency": round(ts / tp / comm.size, 4), "max_error": worst, "ok": ok}), flush=True)
    return 0 if comm.bcast(ok, root=ROOT) else 1


if __name__ == "__main__":
    raise SystemExit(main())
