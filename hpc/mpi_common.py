"""Shared MPI helpers (distributed-memory model, Labs 6-9).

Run any hpc.mpi_* program with

    mpiexec -n 4 python -m hpc.mpi_pagerank

or through ``python -m hpc.mpirun -n 4 hpc.mpi_pagerank`` which finds mpiexec.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from mpi4py import MPI

ROOT = 0


def block_counts(n: int, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Block decomposition: the first n % p ranks get one extra item."""
    counts = np.full(p, n // p, dtype=np.int64)
    counts[: n % p] += 1
    displs = np.zeros(p, dtype=np.int64)
    np.cumsum(counts[:-1], out=displs[1:])
    return counts, displs


def scatterv(comm: MPI.Comm, data: np.ndarray | None, counts: np.ndarray, dtype: Any) -> np.ndarray:
    """MPI_Scatterv of contiguous blocks (uneven blocks allowed)."""
    displs = np.concatenate(([0], np.cumsum(counts[:-1])))
    local = np.empty(int(counts[comm.rank]), dtype=dtype)
    mpi_type = MPI._typedict[np.dtype(dtype).char]
    send = [data, counts, displs, mpi_type] if comm.rank == ROOT else None
    comm.Scatterv(send, [local, mpi_type], root=ROOT)
    return local


def gatherv(comm: MPI.Comm, local: np.ndarray, counts: np.ndarray) -> np.ndarray | None:
    """MPI_Gatherv: blocks arrive at the root in rank order."""
    displs = np.concatenate(([0], np.cumsum(counts[:-1])))
    mpi_type = MPI._typedict[local.dtype.char]
    out = np.empty(int(counts.sum()), dtype=local.dtype) if comm.rank == ROOT else None
    comm.Gatherv([local, mpi_type], [out, counts, displs, mpi_type] if comm.rank == ROOT else None, root=ROOT)
    return out


def idle_barrier(comm: MPI.Comm) -> None:
    """Barrier whose waiting ranks sleep instead of spinning. Used while rank 0
    times the serial reference: spinning ranks would slow that reference down
    and make the parallel speedup look better than it is."""
    request = comm.Ibarrier()
    while not request.Test():
        time.sleep(0.005)


class Clock:
    """Splits a rank's time into computation and communication (MPI_Wtime)."""

    def __init__(self) -> None:
        self.comm_s = 0.0
        self.start = self._mark = MPI.Wtime()

    def computing(self) -> None:
        """Call right after a communication step."""
        now = MPI.Wtime()
        self.comm_s += now - self._mark
        self._mark = now

    def communicating(self) -> None:
        """Call right before a communication step."""
        self._mark = MPI.Wtime()

    @property
    def total(self) -> float:
        return MPI.Wtime() - self.start


def slowest(comm: MPI.Comm, value: float) -> float | None:
    """Parallel time = the slowest rank's time (MPI_Reduce with MPI_MAX)."""
    return comm.reduce(value, op=MPI.MAX, root=ROOT)
