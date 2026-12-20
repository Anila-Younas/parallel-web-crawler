"""Reproduce every final-project result, one step after another.

    py -3.14 scripts/reproduce_all.py              # all steps (long: run plugged in)
    py -3.14 scripts/reproduce_all.py --only 3 7   # chosen steps
    py -3.14 scripts/reproduce_all.py --list       # print the commands, run nothing

Each step is a normal command you can also run by hand. Outputs go to
results/<name>/ (raw.csv, summary.csv, system_info.json). Steps stop at the
first failure (a non-zero exit, e.g. a verification FAIL).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

PY = [sys.executable]
STEPS: list[tuple[str, str, list[str]]] = [
    ("0", "tests", ["-m", "pytest", "-q"]),
    ("1", "cold vs warm parse pool", ["-m", "experiments.run_matrix", "--sizes", "small", "--variants", "seq",
                                      "hybrid-process", "hybrid-process-warm", "--workers", "1", "2", "4", "8", "10",
                                      "12", "--reps", "5", "--out", "results/pool_start"]),
    ("2", "router fixed/static/adaptive", ["-m", "experiments.run_matrix", "--sizes", "small", "--variants", "seq",
                                           "hybrid-process", "hybrid-static", "hybrid-adaptive", "--workers", "1", "2",
                                           "4", "8", "10", "12", "--reps", "5", "--out", "results/router"]),
    ("3", "backpressure", ["-m", "experiments.backpressure", "--size", "medium", "--queues", "1", "4", "32", "100000",
                           "--mixes", "8x2", "8x8", "--reps", "3", "--out", "results/backpressure"]),
    ("4a", "parser agreement", ["-m", "experiments.parser_agreement", "--size", "small", "--out", "results/parsers"]),
    ("4b", "GIL / parser backends", ["-m", "experiments.gil_comparison", "--parsers", "lxml", "html.parser",
                                     "--workers", "1", "2", "4", "8", "--reps", "3", "--pages", "100",
                                     "--out", "results/gil", "--overwrite"]),
    ("5", "intra-page structure", ["-m", "experiments.intrapage_structure", "--sizes-kb", "128", "512", "2048",
                                   "--chunks", "4", "--reps", "3", "--out", "results/intrapage_structure"]),
    ("6", "dynamic content", ["-m", "experiments.dynamic_site", "--reps", "3", "--out", "results/dynamic"]),
    ("7a", "analytics (PageRank, TF-IDF, MinHash)", ["-m", "analytics.bench", "--sizes", "small", "medium",
                                                     "--workers", "1", "2", "4", "8", "--reps", "3",
                                                     "--out", "results/analytics_final"]),
    ("7b", "PageRank on the crawled graph", ["-m", "experiments.pagerank_crawl", "--size", "medium",
                                             "--workers", "2", "4", "8", "--reps", "3", "--out", "results/pagerank_crawl"]),
    ("8", "dashboard streaming overhead", ["-m", "experiments.dashboard_overhead", "--size", "small", "--reps", "3",
                                           "--out", "results/dashboard_overhead"]),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", help="step ids to run, e.g. 3 7a")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    steps = [s for s in STEPS if not a.only or s[0] in a.only]
    for sid, name, args in steps:
        cmd = PY + args
        print(f"[{sid}] {name}: {' '.join(['py -3.14'] + args)}", flush=True)
        if a.list:
            continue
        t0 = time.perf_counter()
        rc = subprocess.call(cmd)
        print(f"[{sid}] exit {rc} after {time.perf_counter() - t0:.0f} s", flush=True)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
