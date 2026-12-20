"""Distributed-memory crawl with MPI: processes between hosts, threads inside (Labs 6-8).

--mode owner   Every rank owns the hosts that hash to it (the idea UbiCrawler
               uses) and fetches only those, so per-host politeness needs no
               communication. After each BFS level, ranks exchange the links
               they found. --exchange picks how:
                 alltoall   one collective call
                 sendrecv   P-1 shifts with MPI_Sendrecv (no circular wait)
               Allreduce(SUM) of the next frontier size decides when to stop.
--mode master  Rank 0 keeps visited and frontier; workers ask for work.
               Point-to-point: rank 0 receives with MPI_ANY_SOURCE, reads the
               sender from the status, and answers with tag WORK or STOP.

Each rank only changes its own data. Rank 0 gathers the records and writes all
output. A final token ring counts the pages again as an independent check.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

import requests
from mpi4py import MPI

from crawler.common import (
    CrawlResult,
    HostRateLimiter,
    RobotsPolicyCache,
    UrlEntry,
    crawl_url,
    is_binary_url,
    normalize_url,
    write_crawl_outputs,
)
from hpc.mpi_common import ROOT, slowest

TAG_WORK, TAG_RESULT, TAG_STOP, TAG_TOKEN, TAG_LINKS = 1, 2, 3, 4, 5


def owner_of(url: str, p: int) -> int:
    return zlib.crc32(urlsplit(url).netloc.lower().encode()) % p


class Fetcher:
    """A rank's fetch threads, each with its own session; returns results only."""

    def __init__(self, threads: int, delay: float, timeout: float, max_bytes: int) -> None:
        self.pool = ThreadPoolExecutor(threads)
        self.local = threading.local()
        self.kw: dict[str, Any] = {
            "min_delay": delay, "timeout": timeout, "max_bytes": max_bytes, "render_mode": "off",
            "robots_cache": RobotsPolicyCache(), "rate_limiter": HostRateLimiter(),
        }

    def one(self, item: tuple[str, int, str]) -> CrawlResult:
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        url, depth, parent = item
        return crawl_url(UrlEntry(0, url, depth, parent), session=self.local.session, **self.kw)

    def many(self, items: list[tuple[str, int, str]]) -> list[CrawlResult]:
        return list(self.pool.map(self.one, items))


def links_of(record: CrawlResult, seed_hosts: set[str]) -> list[str]:
    out = []
    for link in record.links:
        norm = normalize_url(link["url"]) if isinstance(link.get("url"), str) else None
        if norm and not is_binary_url(norm) and urlsplit(norm).netloc.lower() in seed_hosts:
            out.append(norm)
    return out


def exchange(comm: MPI.Comm, outbox: list[list], how: str) -> list:
    """Personalized all-to-all: outbox[r] goes to rank r."""
    if how == "alltoall":
        return [item for part in comm.alltoall(outbox) for item in part]
    received = list(outbox[comm.rank])
    for shift in range(1, comm.size):
        dest, source = (comm.rank + shift) % comm.size, (comm.rank - shift) % comm.size
        received += comm.sendrecv(outbox[dest], dest=dest, sendtag=TAG_LINKS, source=source, recvtag=TAG_LINKS)
    return received


def crawl_owner(comm, seeds, hosts, depth_limit, fetcher, how) -> list[CrawlResult]:
    visited: set[str] = set()  # only URLs this rank owns
    frontier = []
    for url in seeds:
        if owner_of(url, comm.size) == comm.rank and url not in visited:
            visited.add(url)
            frontier.append((url, 0, ""))
    mine: list[CrawlResult] = []
    for depth in range(depth_limit + 1):
        records = fetcher.many(frontier)
        mine += records
        for r in records:  # a redirect target counts as visited if we own it
            final = normalize_url(r.final_url) if r.final_url else None
            if final and owner_of(final, comm.size) == comm.rank:
                visited.add(final)
        outbox: list[list] = [[] for _ in range(comm.size)]
        sent: set[str] = set()
        for r in records:
            for url in links_of(r, hosts):
                if url not in sent:
                    sent.add(url)
                    outbox[owner_of(url, comm.size)].append((url, depth + 1, r.final_url or r.url))
        frontier = []
        for item in sorted(exchange(comm, outbox, how)):
            if item[0] not in visited:
                visited.add(item[0])
                frontier.append(item)
        if comm.allreduce(len(frontier), op=MPI.SUM) == 0:
            break
    return mine


def crawl_master(comm, seeds, hosts, depth_limit, fetcher) -> list[CrawlResult]:
    """Level-BFS task farm; a worker gets a new page as soon as it returns one."""
    mine: list[CrawlResult] = []
    status = MPI.Status()
    if comm.rank != ROOT:
        while True:
            item = comm.recv(source=ROOT, tag=MPI.ANY_TAG, status=status)
            if status.Get_tag() == TAG_STOP:
                return mine
            record = fetcher.one(item)
            mine.append(record)
            comm.send((record.final_url, record.url, links_of(record, hosts)), dest=ROOT, tag=TAG_RESULT)
    visited = set(seeds)
    frontier = [(u, 0, "") for u in dict.fromkeys(seeds)]
    for depth in range(depth_limit + 1):
        todo, replies = iter(frontier), []
        active = 0
        for worker in range(1, comm.size):
            item = next(todo, None)
            if item is not None:
                comm.send(item, dest=worker, tag=TAG_WORK)
                active += 1
        while active:
            replies.append(comm.recv(source=MPI.ANY_SOURCE, tag=TAG_RESULT, status=status))
            item = next(todo, None)
            if item is None:
                active -= 1
            else:
                comm.send(item, dest=status.Get_source(), tag=TAG_WORK)
        visited.update(filter(None, (normalize_url(f) for f, _, _ in replies if f)))
        frontier = []
        for final, url, links in sorted(replies, key=lambda r: r[1]):
            for link in links:
                if link not in visited:
                    visited.add(link)
                    frontier.append((link, depth + 1, final or url))
        if not frontier:
            break
    for worker in range(1, comm.size):
        comm.send(None, dest=worker, tag=TAG_STOP)
    return mine


def ring_count(comm: MPI.Comm, local: int) -> int | None:
    """Token ring: rank 0 starts, each rank adds its count, rank 0 gets the total."""
    if comm.size == 1:
        return local
    prev, nxt = (comm.rank - 1) % comm.size, (comm.rank + 1) % comm.size
    if comm.rank == ROOT:
        comm.send(local, dest=nxt, tag=TAG_TOKEN)
        return comm.recv(source=prev, tag=TAG_TOKEN)
    comm.send(comm.recv(source=prev, tag=TAG_TOKEN) + local, dest=nxt, tag=TAG_TOKEN)
    return None


def main() -> int:
    comm = MPI.COMM_WORLD
    ap = argparse.ArgumentParser(description="Distributed crawl (hybrid MPI + threads).")
    ap.add_argument("input_file", help="seed URLs, one per line (read by rank 0)")
    ap.add_argument("--mode", choices=("owner", "master"), default="owner")
    ap.add_argument("--exchange", choices=("alltoall", "sendrecv"), default="alltoall")
    ap.add_argument("--threads", type=int, default=1, help="fetch threads per process (owner mode)")
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--delay", type=float, default=0.1, help="per-host delay in seconds")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--max-bytes", type=int, default=2 * 1024 * 1024)
    ap.add_argument("--output", help="results CSV (pages.jsonl is written next to it)")
    args = ap.parse_args()
    if args.mode == "master" and comm.size < 2:
        ap.error("--mode master needs at least 2 processes")
    seeds = None
    if comm.rank == ROOT:
        from crawler.common import load_urls

        seeds = [u for u in (normalize_url(e.url) for e in load_urls(args.input_file)) if u]
    seeds = comm.bcast(seeds, root=ROOT)
    hosts = {urlsplit(u).netloc.lower() for u in seeds}
    fetcher = Fetcher(args.threads if args.mode == "owner" else 1, args.delay, args.timeout, args.max_bytes)
    comm.Barrier()
    start = MPI.Wtime()
    if args.mode == "owner":
        mine = crawl_owner(comm, seeds, hosts, args.depth, fetcher, args.exchange)
    else:
        mine = crawl_master(comm, seeds, hosts, args.depth, fetcher)
    elapsed = slowest(comm, MPI.Wtime() - start)
    per_rank = comm.gather(len(mine), root=ROOT)
    parts = comm.gather(mine, root=ROOT)
    ring = ring_count(comm, len(mine))
    if comm.rank == ROOT:
        merged = sorted((r for part in parts for r in part), key=lambda r: (r.depth, r.url))
        records = [dataclasses.replace(r, id=i) for i, r in enumerate(merged, 1)]
        if args.output:
            write_crawl_outputs(args.output, records)
        print(json.dumps({
            "cmd": "crawl", "variant": args.mode + ("" if args.mode == "master" else "-" + args.exchange),
            "processes": comm.size, "threads": args.threads, "time_s": round(elapsed, 4), "rows": len(records),
            "pages_per_rank": per_rank, "ring_total": ring, "ok": ring == len(records)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
