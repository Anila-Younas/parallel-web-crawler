"""Why mpi_crawl exchanges links with MPI_Sendrecv: the circular-wait problem (Lab 6).

Every rank sends a block of links to its right neighbour and receives one from
its left neighbour.

    --order unsafe    INTENTIONALLY INCORRECT. Everybody sends first. Small
                      messages fit in MPI's internal buffer and it "works";
                      an unbuffered one waits for a receiver that is itself
                      still sending, so every rank waits on the next.
                      How much is buffered depends on the MPI library; add
                      --synchronous (MPI_Ssend, never buffered) to see the
                      deadlock on any library and at any size.
    --order evenodd   even ranks send first, odd ranks receive first
    --order sendrecv  MPI pairs the two operations

A watchdog aborts the job after --limit seconds so a deadlock cannot hang the
terminal (exit code 3).
"""

from __future__ import annotations

import argparse
import sys
import threading

import numpy as np
from mpi4py import MPI


def main() -> int:
    comm = MPI.COMM_WORLD
    ap = argparse.ArgumentParser(description="Neighbour exchange orders.")
    ap.add_argument("--order", choices=("unsafe", "evenodd", "sendrecv"), default="sendrecv")
    ap.add_argument("--size", type=int, default=1_000_000, help="integers per message")
    ap.add_argument("--synchronous", action="store_true", help="use MPI_Ssend instead of MPI_Send")
    ap.add_argument("--limit", type=float, default=5.0)
    args = ap.parse_args()
    if comm.size < 2 or (args.order == "evenodd" and comm.size % 2):
        ap.error("needs at least 2 processes, and an even number for evenodd")
    right, left = (comm.rank + 1) % comm.size, (comm.rank - 1) % comm.size
    out, got = np.full(args.size, comm.rank, dtype=np.int32), np.empty(args.size, dtype=np.int32)

    def abort() -> None:
        if comm.rank == 0:
            print(f"DEADLOCK: no progress after {args.limit:g} s, aborting", flush=True)
        comm.Abort(3)

    send = comm.Ssend if args.synchronous else comm.Send
    watchdog = threading.Timer(args.limit, abort)
    watchdog.daemon = True
    watchdog.start()
    if args.order == "sendrecv":
        comm.Sendrecv(out, dest=right, recvbuf=got, source=left)
    elif args.order == "unsafe" or comm.rank % 2 == 0:
        send(out, dest=right)
        comm.Recv(got, source=left)
    else:
        comm.Recv(got, source=left)
        send(out, dest=right)
    watchdog.cancel()
    ok = comm.reduce(bool((got == left).all()), op=MPI.LAND, root=0)
    if comm.rank == 0:
        print(f"{args.order}: {args.size} integers per message, {'PASS' if ok else 'FAIL'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
