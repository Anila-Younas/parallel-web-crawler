"""Measure the OpenMP and MPI parts (hpc/) and write results/labs/*.csv.

    py -3.14 -m experiments.lab_bench                 (about 3-5 minutes)
    py -3.14 -m experiments.lab_bench --only omp mpi  (choose parts)

omp    hpc.native commands for 1, 2, 4, 8, 12 threads on one generated corpus
mpi    PageRank strong and weak scaling, distributed sort and planning
crawl  MPI crawl of a synthetic site, compared with the serial crawler

OpenMP times come from gcc inside WSL on Windows, MPI times from Windows
processes, so compare numbers within one file only.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from analytics.corpus import generate_corpus
from crawler.common import CrawlResult, UrlEntry
from crawler.sequential import crawl_entries_sequential
from experiments.sysinfo import collect_system_info
from experiments.synthetic_site import SiteSpec, SyntheticSiteProcess, crawl_kwargs_for, get_preset
from hpc import mpirun
from hpc.native import COMMANDS, Toolchain, export_corpus, run_command, with_speedup, write_csv

CHECKED = ("status", "title", "content_hash", "word_count", "link_count", "page_size_bytes")


def keep_awake() -> None:
    """Windows: no sleep or screen-off until this process exits (sleep would
    end up inside the timings). Power settings are not changed."""
    if sys.platform == "win32":
        import ctypes

        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x1 | 0x2)


def json_lines(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


def run_mpi(n: int, module: str, args: Sequence[str], timeout: float = 300) -> list[dict[str, Any]]:
    r = mpirun.run(n, module, args, capture=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"{module} with {n} processes failed:\n{r.stdout}\n{r.stderr}")
    return json_lines(r.stdout)


def crawl_mismatches(reference: Sequence[CrawlResult], csv_file: Path) -> list[str]:
    """Same URL set, and same content per URL, as the serial crawl."""
    with csv_file.open(encoding="utf-8-sig", newline="") as f:
        got = {r["url"]: r for r in csv.DictReader(f)}
    want = {r.url: r.to_csv_row() for r in reference}
    problems = [f"URL sets differ: {len(want.keys() ^ got.keys())}"] if want.keys() != got.keys() else []
    for url in sorted(want.keys() & got.keys()):
        problems += [f"{url}: {k}" for k in CHECKED if str(want[url][k]) != got[url][k]]
    return problems


def bench_crawl(spec: SiteSpec, configs: Sequence[tuple[int, list[str]]], reps: int) -> list[dict[str, Any]]:
    rows = []
    kw = crawl_kwargs_for(spec)
    with SyntheticSiteProcess(spec) as site, tempfile.TemporaryDirectory() as tmp:
        seeds = Path(tmp) / "seeds.txt"
        seeds.write_text("\n".join(site.seed_urls()), encoding="utf-8")
        entries = [UrlEntry(i, u) for i, u in enumerate(site.seed_urls(), 1)]
        for rep in range(1, reps + 1):
            t = time.perf_counter()
            reference = crawl_entries_sequential(entries, **kw)
            serial = time.perf_counter() - t
            for n, extra in configs:
                out = Path(tmp) / f"r{rep}_{n}" / "results.csv"
                out.parent.mkdir(exist_ok=True)
                row = run_mpi(n, "hpc.mpi_crawl", [
                    str(seeds), "--depth", "64", "--delay", "0", "--timeout", "30",
                    "--max-bytes", str(kw["max_bytes"]), "--output", str(out), *extra])[0]
                row["ok"] = row["ok"] and not crawl_mismatches(reference, out)
                row.update(rep=rep, serial_s=round(serial, 4), speedup=round(serial / row["time_s"], 4))
                rows.append(row)
                print(json.dumps(row), flush=True)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmarks for the hpc package.")
    ap.add_argument("--only", nargs="+", choices=("omp", "mpi", "crawl"), default=["omp", "mpi", "crawl"])
    ap.add_argument("--docs", type=int, default=8_000)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--crawl-size", default="small")
    ap.add_argument("--out", type=Path, default=Path("results/labs"))
    args = ap.parse_args(argv)
    keep_awake()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "system_info.json").write_text(json.dumps(collect_system_info(), indent=2), encoding="utf-8")
    rows: list[dict[str, Any]] = []
    if "omp" in args.only:
        with tempfile.TemporaryDirectory() as tmp:
            tc = Toolchain()
            exe = tc.build(tmp)
            data = export_corpus(generate_corpus(args.docs), Path(tmp) / "corpus.bin")
            part = []
            for cmd in COMMANDS:
                for p in (1, 2, 4, 8, 12):
                    for row in run_command(tc, exe, data, cmd, p, args.reps, 48):
                        if "variant" in row:
                            part.append(with_speedup(row))
                            print(json.dumps(row), flush=True)
            write_csv(part, args.out / "openmp.csv")
            rows += part
    if "mpi" in args.only:
        part = []
        for n in (1, 2, 4, 8):
            part += run_mpi(n, "hpc.mpi_pagerank", ["--nodes", "800000", "--reps", str(args.reps)])
            part += run_mpi(n, "hpc.mpi_pagerank", ["--nodes", "200000", "--weak", "--reps", str(args.reps)])
            part += run_mpi(n, "hpc.mpi_plan", ["--pages", "1000000", "--reps", str(args.reps)])
            print("\n".join(json.dumps(r) for r in part if r["processes"] == n), flush=True)
        write_csv(part, args.out / "mpi.csv")
        rows += part
    if "crawl" in args.only:
        configs = [(1, []), (2, []), (4, []), (4, ["--exchange", "sendrecv"]), (4, ["--threads", "2"]),
                   (5, ["--mode", "master"])]
        part = bench_crawl(get_preset(args.crawl_size), configs, args.reps)
        write_csv(part, args.out / "mpi_crawl.csv")
        rows += part
    bad = [r for r in rows if not r["ok"] and "INCORRECT" not in r["variant"]]
    print(f"{len(rows)} measurements, {len(bad)} failed checks -> {args.out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
