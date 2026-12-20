"""Step 7 (real graph): PageRank on the link graph the crawler actually collected.

Crawls a synthetic site (serial crawler), builds the page -> page link graph
from the results, and times serial vs shared-memory parallel PageRank
(analytics.pagerank) with compute and synchronization time separated.

    py -3.14 -m experiments.pagerank_crawl --size medium --workers 1 2 4 --reps 3
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from typing import Sequence

import numpy as np

from analytics import pagerank
from crawler.common import UrlEntry
from crawler.sequential import crawl_entries_sequential
from experiments.synthetic_site import SyntheticSite, crawl_kwargs_for, get_preset
from experiments.sysinfo import write_system_info


def crawled_graph(size: str) -> tuple[int, np.ndarray, np.ndarray]:
    spec = get_preset(size)
    with SyntheticSite(spec) as site:
        entries = [UrlEntry(i + 1, u) for i, u in enumerate(site.seed_urls())]
        res = crawl_entries_sequential(entries, frontier_mode="level", **crawl_kwargs_for(spec))
    index = {r.url: i for i, r in enumerate(res)}
    src, dst = [], []
    for i, r in enumerate(res):
        for link in r.links:
            j = index.get(link.get("url", ""))
            if j is not None and j != i:
                src.append(i)
                dst.append(j)
    return len(res), np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", default="medium")
    ap.add_argument("--workers", nargs="+", type=int, default=[2, 4])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="results/pagerank_crawl")
    a = ap.parse_args(argv)
    n, src, dst = crawled_graph(a.size)
    g = pagerank.Graph.from_edges(n, src, dst)
    ref = pagerank.pagerank_serial(g)
    rows = []
    for rep in range(a.reps):
        r = pagerank.pagerank_serial(g)
        rows.append({"variant": "seq", "workers": 1, "rep": rep, "wall_s": r.wall_s, "compute_s": r.compute_s,
                     "sync_s": r.sync_s, "iterations": r.iterations, "ok": True})
        for p in a.workers:
            for v in pagerank.PARTITIONS:
                r = pagerank.pagerank_parallel(g, p, v)
                ok = r.iterations == ref.iterations and float(np.abs(r.ranks - ref.ranks).max()) <= 1e-9
                rows.append({"variant": v, "workers": p, "rep": rep, "wall_s": r.wall_s, "compute_s": r.compute_s,
                             "sync_s": r.sync_s, "iterations": r.iterations, "ok": ok})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "raw.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    t_seq = statistics.mean(r["wall_s"] for r in rows if r["variant"] == "seq")
    print(f"graph: {n} pages, {len(src)} links, {ref.iterations} iterations, serial {t_seq:.4f} s")
    for v in sorted({(r["variant"], r["workers"]) for r in rows if r["variant"] != "seq"}):
        g_ = [r for r in rows if (r["variant"], r["workers"]) == v]
        t = statistics.mean(r["wall_s"] for r in g_)
        print(v, f"{t:.4f}s S={t_seq / t:.2f} sync={statistics.mean((r['sync_s'] or 0) for r in g_):.4f}s ok={all(r['ok'] for r in g_)}")
    write_system_info(out / "system_info.json", extra={"experiment": "pagerank_crawl", "size": a.size, "nodes": n,
                                                       "edges": int(len(src))})
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
