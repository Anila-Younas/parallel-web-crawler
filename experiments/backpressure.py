"""Step 3: parse-queue size sweep (backpressure).

For each queue size Q and (fetch threads, parse processes) mix, crawl the same
synthetic site with the hybrid process pipeline and record throughput, peak
memory (this process + children), time fetch threads spent blocked on a full
queue, and the deepest the queue got. Output is verified against the serial
crawl. The pool is started before the timer (warm), so Q is the only change.

    py -3.14 -m experiments.backpressure --size medium --queues 1 4 32 100000 --mixes 8x2 8x8 --reps 3
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
import warnings
from pathlib import Path
from typing import Sequence

from crawler.common import WorkerOversubscriptionWarning
from crawler.parallel import crawl_entries_parallel
from crawler.pipeline import start_parse_pool
from crawler.sequential import crawl_entries_sequential
from experiments.compare import EXACT, compare_results
from experiments.run_matrix import _PeakRss, _entries_for
from experiments.synthetic_site import SyntheticSiteProcess, crawl_kwargs_for, get_preset
from experiments.sysinfo import write_system_info

FIELDS = ("size", "queue_size", "fetch_workers", "parse_workers", "rep", "wall_s", "pages", "pages_per_s",
          "peak_rss_mb", "put_blocked_s", "max_queue_depth", "verified")


def run(size: str, queues: Sequence[int], mixes: Sequence[tuple[int, int]], reps: int, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    spec = get_preset(size)
    rows: list[dict] = []
    with SyntheticSiteProcess(spec) as site:
        entries = _entries_for(site)
        kw = crawl_kwargs_for(spec)
        ref = crawl_entries_sequential(entries, frontier_mode="level", **kw)
        for rep in range(1, reps + 1):
            for fw, pw in mixes:
                for q in queues:
                    pool, _ = start_parse_pool("process", pw)
                    stats: dict = {}
                    try:
                        with warnings.catch_warnings(), _PeakRss() as peak:
                            warnings.simplefilter("ignore", WorkerOversubscriptionWarning)
                            t0 = time.perf_counter()
                            res = crawl_entries_parallel(
                                entries, max_workers=fw, parse_mode="process", parse_workers=pw,
                                parse_queue_size=q, parse_pool=pool, run_stats=stats, **kw)
                            wall = time.perf_counter() - t0
                    finally:
                        pool.shutdown(wait=True)
                    ok = compare_results(ref, res, level=EXACT) == []
                    row = {"size": size, "queue_size": q, "fetch_workers": fw, "parse_workers": pw, "rep": rep,
                           "wall_s": round(wall, 4), "pages": len(res), "pages_per_s": round(len(res) / wall, 2),
                           "peak_rss_mb": round(peak.peak_mb, 1),
                           "put_blocked_s": round(stats["put_blocked_ms"] / 1000, 3),
                           "max_queue_depth": stats["max_queue_depth"], "verified": "PASS-exact" if ok else "FAIL"}
                    rows.append(row)
                    print(row, flush=True)
    with (out / "raw.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["fetch_workers"], r["parse_workers"], r["queue_size"]), []).append(r)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["fetch_workers", "parse_workers", "queue_size", "n", "mean_wall_s", "std_wall_s",
                    "mean_pages_per_s", "mean_peak_rss_mb", "mean_put_blocked_s", "max_queue_depth", "all_verified"])
        for (fw, pw, q), g in sorted(groups.items()):
            walls = [r["wall_s"] for r in g]
            w.writerow([fw, pw, q, len(g), round(statistics.mean(walls), 3),
                        round(statistics.stdev(walls), 3) if len(g) > 1 else "",
                        round(statistics.mean(r["pages_per_s"] for r in g), 2),
                        round(statistics.mean(r["peak_rss_mb"] for r in g), 1),
                        round(statistics.mean(r["put_blocked_s"] for r in g), 3),
                        max(r["max_queue_depth"] for r in g), all(r["verified"] == "PASS-exact" for r in g)])
    write_system_info(out / "system_info.json", extra={"experiment": "backpressure", "size": size})
    return 0 if all(r["verified"] == "PASS-exact" for r in rows) else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", default="medium")
    ap.add_argument("--queues", nargs="+", type=int, default=[1, 4, 32, 100_000])
    ap.add_argument("--mixes", nargs="+", default=["8x2", "8x8"], help="FETCHxPARSE, e.g. 8x2")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="results/backpressure")
    a = ap.parse_args(argv)
    mixes = [tuple(int(x) for x in m.lower().split("x")) for m in a.mixes]
    return run(a.size, a.queues, mixes, a.reps, Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())
