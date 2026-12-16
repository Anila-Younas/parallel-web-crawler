"""A3 benchmark matrix for the analytics stage (MinHash, TF-IDF, PageRank).

    py -3.14 -m analytics.bench                       # full matrix -> results/analytics/
    py -3.14 -m analytics.bench --sizes small --reps 2 --suites minhash

Timed region (wall_s): the analytics computation only, from the first task
submission to the final assembled result in the coordinator (includes IPC,
shuffles, barriers and coordinator reductions). Excluded: corpus/graph
generation, copying data into shared memory, process spawn and warm-up
(reported separately as pool_startup_s), verification, file I/O.
Protocol per (suite, size): one untimed serial run (warm-up + reference);
then for each p a warm pool, and for each rep the variants in a seeded
shuffled order with gc.collect() before each timed run. Every parallel
result is verified against the serial reference.
"""

from __future__ import annotations

import argparse
import csv
import gc
import random
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from analytics import minhash, pagerank, tfidf
from analytics.corpus import CORPUS_PRESETS, GRAPH_PRESETS, generate_corpus, generate_graph
from analytics.shared import SCHEMES, SharedTexts, WorkerPool
from experiments.run_matrix import _fmt, read_raw_rows, summarize, write_summary
from experiments.sysinfo import gil_enabled, write_system_info

SUITES = ("minhash", "tfidf", "pagerank")
VARIANTS = {"minhash": SCHEMES, "tfidf": SCHEMES, "pagerank": pagerank.PARTITIONS}
DEFAULT_WORKERS = (1, 2, 4, 8, 10, 12)
QUERIES = ("kaloka mira", "tupo sine dera", "lomi", "zuhe bofi gujane", "nonexistentterm")

RAW_FIELDS = (
    "run_uid", "started_at_utc", "suite", "size", "n_items", "variant", "workers", "rep",
    "wall_s", "stage1_s", "stage2_s", "sync_s", "imbalance", "iterations", "pool_startup_s",
    "verified", "gil_enabled", "python_version",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _Writer:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        self.handle = path.open("a", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=RAW_FIELDS)
        if new:
            self.writer.writeheader()

    def write(self, row: dict[str, Any]) -> None:
        self.writer.writerow({k: _fmt(row.get(k)) for k in RAW_FIELDS})
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


# ---------------------------------------------------------------------------
# One suite/size
# ---------------------------------------------------------------------------


def _text_suite(suite: str, size: str, n: int, workers, reps, seed, writer, done) -> None:
    corpus = generate_corpus(n, seed)
    if suite == "minhash":
        ref = minhash.dedup_serial(corpus.texts, n)  # untimed warm-up + reference
        def serial():
            r = minhash.dedup_serial(corpus.texts, n)
            return r, r.clusters == ref.clusters, (r.signature_s, r.lsh_s)
        def parallel(pool, scheme):
            r = minhash.dedup_parallel(pool, n, scheme)
            return r, r.clusters == ref.clusters, (r.signature_s, r.lsh_s)
    else:
        ref = tfidf.build_serial(corpus.texts, n)
        ref_hits = [ref.search(q, 10) for q in QUERIES]
        def check(ix):
            return not tfidf.compare_indexes(ref, ix) and all(
                tfidf.same_results(h, ix.search(q, 10)) for q, h in zip(QUERIES, ref_hits)
            )
        def serial():
            ix = tfidf.build_serial(corpus.texts, n)
            return ix, check(ix), (ix.map_s, ix.reduce_s)
        def parallel(pool, scheme):
            ix = tfidf.build_parallel(pool, n, scheme)
            return ix, check(ix), (ix.map_s, ix.reduce_s)

    shared = SharedTexts(corpus.texts)
    try:
        for p in workers:
            variants = ["seq"] if p == 1 else []
            variants += [v for v in VARIANTS[suite] if (suite, size, v, p) not in done]
            variants = [v for v in variants if not (v == "seq" and (suite, size, "seq", 1) in done)]
            if not variants:
                continue
            pool = WorkerPool(p, shared) if any(v != "seq" for v in variants) else None
            try:
                for rep in range(reps):
                    order = list(variants)
                    random.Random(f"{seed}:{suite}:{size}:{p}:{rep}").shuffle(order)
                    for variant in order:
                        gc.collect()
                        started = _now()
                        if variant == "seq":
                            res, ok, (s1, s2) = serial()
                        else:
                            res, ok, (s1, s2) = parallel(pool, variant)
                        writer.write({
                            "run_uid": uuid.uuid4().hex[:12], "started_at_utc": started, "suite": suite,
                            "size": size, "n_items": n, "variant": variant, "workers": 1 if variant == "seq" else p,
                            "rep": rep, "wall_s": s1 + s2, "stage1_s": s1, "stage2_s": s2,
                            "imbalance": getattr(res, "imbalance", 0.0),
                            "pool_startup_s": pool.startup_s if pool and variant != "seq" else None,
                            "verified": "PASS-exact" if ok else "FAIL",
                            "gil_enabled": gil_enabled(), "python_version": sys.version.split()[0],
                        })
                        print(f"{suite:8s} {size:6s} {variant:7s} p={p:<2d} rep={rep} {s1 + s2:8.3f}s {'ok' if ok else 'FAIL'}", flush=True)
            finally:
                if pool:
                    pool.close()
    finally:
        shared.close()


def _pagerank_suite(size: str, n: int, workers, reps, seed, writer, done) -> None:
    src, dst = generate_graph(n, seed)
    g = pagerank.Graph.from_edges(n, src, dst)
    ref = pagerank.pagerank_serial(g)
    for p in workers:
        variants = (["seq"] if p == 1 else []) + list(pagerank.PARTITIONS)
        variants = [v for v in variants if (("pagerank", size, v, 1 if v == "seq" else p) not in done)]
        for rep in range(reps):
            order = list(variants)
            random.Random(f"{seed}:pagerank:{size}:{p}:{rep}").shuffle(order)
            for variant in order:
                gc.collect()
                started = _now()
                if variant == "seq":
                    r = pagerank.pagerank_serial(g)
                else:
                    r = pagerank.pagerank_parallel(g, p, variant)
                ok = r.iterations == ref.iterations and float(np.abs(r.ranks - ref.ranks).max()) <= 1e-9
                writer.write({
                    "run_uid": uuid.uuid4().hex[:12], "started_at_utc": started, "suite": "pagerank",
                    "size": size, "n_items": n, "variant": variant, "workers": 1 if variant == "seq" else p,
                    "rep": rep, "wall_s": r.wall_s, "stage1_s": r.compute_s or None, "stage2_s": r.coord_s or None,
                    "sync_s": r.sync_s or None, "imbalance": r.imbalance, "iterations": r.iterations,
                    "pool_startup_s": r.startup_s or None, "verified": "PASS-1e-9" if ok else "FAIL",
                    "gil_enabled": gil_enabled(), "python_version": sys.version.split()[0],
                })
                print(f"pagerank {size:6s} {variant:7s} p={p:<2d} rep={rep} {r.wall_s:8.3f}s {'ok' if ok else 'FAIL'}", flush=True)


def run(suites, sizes, workers, reps, seed, out: Path, resume: bool) -> int:
    raw = out / "raw_runs.csv"
    if raw.exists() and not resume:
        print(f"{raw} exists; pass --resume to add missing runs or choose another --out", file=sys.stderr)
        return 2
    counts: dict[tuple, int] = {}
    for r in read_raw_rows(raw):
        key = (r["suite"], r["size"], r["variant"], int(r["workers"]))
        counts[key] = counts.get(key, 0) + 1
    done = {k for k, c in counts.items() if c >= reps}
    write_system_info(out / "system_info.json", {"timed_region": __doc__.split("Timed region")[1].split("Protocol")[0].strip()})
    writer = _Writer(raw)
    try:
        for suite in suites:
            for size in sizes:
                if suite == "pagerank":
                    _pagerank_suite(size, GRAPH_PRESETS[size], workers, reps, seed, writer, done)
                else:
                    _text_suite(suite, size, CORPUS_PRESETS[size], workers, reps, seed, writer, done)
    finally:
        writer.close()
    rows = read_raw_rows(raw)
    write_summary(out / "summary.csv", summarize(rows))
    from experiments.plots import make_plots

    make_plots(out / "summary.csv", out / "plots")
    failed = sum(1 for r in rows if r["verified"] == "FAIL")
    print(f"{len(rows)} raw rows; {failed} verification failures; summary + plots in {out}")
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analytics benchmark matrix (serial vs parallel, verified).")
    parser.add_argument("--suites", nargs="+", default=list(SUITES), choices=SUITES)
    parser.add_argument("--sizes", nargs="+", default=["small", "medium", "large"], choices=sorted(CORPUS_PRESETS))
    parser.add_argument("--workers", nargs="+", type=int, default=list(DEFAULT_WORKERS))
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=440)
    parser.add_argument("--out", default="results/analytics")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if 1 not in args.workers:
        parser.error("--workers must include 1 (serial baseline)")
    return run(args.suites, args.sizes, sorted(set(args.workers)), args.reps, args.seed, Path(args.out), args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
