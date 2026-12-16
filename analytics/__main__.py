"""Run analytics on a corpus.db.

    py -3.14 -m analytics.corpus generate --docs small --out corpus.db
    py -3.14 -m analytics.corpus import results/pages.jsonl --out corpus.db
    py -3.14 -m analytics dedup    --db corpus.db --workers 4 --scheme dynamic
    py -3.14 -m analytics pagerank --db corpus.db --workers 4 --top 10
    py -3.14 -m analytics search   --db corpus.db --workers 4 "some query" -k 10
--workers 1 runs the serial baseline.
"""

from __future__ import annotations

import argparse
from typing import Sequence

from analytics import minhash, pagerank, tfidf
from analytics.corpus import Corpus
from analytics.shared import SCHEMES, SharedTexts, WorkerPool


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m analytics", description=__doc__.split("\n\n")[0])
    parser.add_argument("task", choices=("dedup", "pagerank", "search"))
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--db", default="corpus.db")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--scheme", choices=SCHEMES, default="dynamic")
    parser.add_argument("--partition", choices=pagerank.PARTITIONS, default="nnz")
    parser.add_argument("--top", "-k", type=int, default=10)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 64:
        parser.error("--workers must be between 1 and 64")
    corpus = Corpus.load_db(args.db)

    if args.task == "pagerank":
        g = pagerank.Graph.from_edges(corpus.n, corpus.src, corpus.dst)
        r = pagerank.pagerank_serial(g) if args.workers == 1 else pagerank.pagerank_parallel(g, args.workers, args.partition)
        print(f"{r.iterations} iterations, L1={r.l1:.3g}, {r.wall_s:.3f}s")
        for i in r.ranks.argsort()[::-1][: args.top].tolist():
            print(f"{r.ranks[i]:.6f}  {corpus.urls[i]}")
        return 0

    if args.workers == 1:
        result = minhash.dedup_serial(corpus.texts, corpus.n) if args.task == "dedup" else tfidf.build_serial(corpus.texts, corpus.n)
    else:
        shared = SharedTexts(corpus.texts)
        try:
            with WorkerPool(args.workers, shared) as pool:
                if args.task == "dedup":
                    result = minhash.dedup_parallel(pool, corpus.n, args.scheme)
                else:
                    result = tfidf.build_parallel(pool, corpus.n, args.scheme)
        finally:
            shared.close()
    if args.task == "dedup":
        print(f"{len(result.clusters)} near-duplicate clusters ({result.candidates} LSH candidate pairs)")
        for c in result.clusters[: args.top]:
            print("  " + ", ".join(corpus.urls[i] for i in c))
    else:
        for doc, score in result.search(args.query, args.top):
            print(f"{score:.4f}  {corpus.urls[doc]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
