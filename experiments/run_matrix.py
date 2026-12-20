"""Assignment 3 benchmark matrix: serial vs parallel crawls over small/medium/large inputs.

What is timed (``wall_s``), identically for every variant:
    perf_counter() immediately before calling the crawl function and
    immediately after it returns. That region contains URL admission, the
    frontier/BFS bookkeeping, every fetch, every parse, and the coordinator's
    result collection and ordering (the "aggregation" step).
What is NOT timed, for every variant:
    starting the synthetic-site server process, building the seed list,
    the untimed warm-up run, gc.collect(), output verification against the
    serial reference, and all file I/O (CSV/JSON writes). No crawl variant
    writes files inside the timed region.

Protocol (per input size):
    1. start the synthetic site in a separate process (no GIL sharing),
    2. one untimed serial crawl: it is the warm-up (sockets, imports, lxml/bs4
       code paths; the server already holds every page in RAM) AND the
       verification reference,
    3. for rep in 1..R: shuffle the configuration list with a seeded RNG and
       run each configuration once; gc.collect() before each run,
    4. verify every timed run (serial reps included, which checks the serial
       crawler's own determinism) against the reference digest.

Outputs (``--out``, default ``results/``):
    raw_runs.csv      one row per timed run (appended + flushed as it happens)
    summary.csv       mean/std per (size, variant, p) with S, E, Karp-Flatt,
                      fitted Amdahl serial fraction f and predicted speedup
    system_info.json  hardware / OS / interpreter / GIL / package evidence
    run_meta.json     command line, presets, timed-region definition

Speedup uses T_seq = mean wall time of the *true sequential* crawler
(``seq``), as planned in Assignment 1 section 7; ``threads`` at p=1 is reported
separately so thread-pool overhead is visible.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import statistics
import sys
import threading
import time
import uuid
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from crawler.common import CrawlResult, UrlEntry, WorkerOversubscriptionWarning
from crawler.parallel import crawl_entries_parallel
from crawler.pipeline import start_parse_pool
from crawler.router import RouterConfig
from crawler.sequential import crawl_entries_sequential
from experiments.compare import EXACT, SET, compare_results, results_digest
from experiments.synthetic_site import (
    PRESETS,
    SiteSpec,
    SyntheticSiteProcess,
    crawl_kwargs_for,
    get_preset,
)
from experiments.sysinfo import gil_enabled, write_system_info

DEFAULT_WORKERS: tuple[int, ...] = (1, 2, 4, 8, 10, 12)
DEFAULT_SIZES: tuple[str, ...] = ("small", "medium", "large")
DEFAULT_REPS = 5
DEFAULT_SEED = 440

TIMED_REGION = (
    "perf_counter around the crawl call only: frontier/BFS bookkeeping + all "
    "fetches + all parses + coordinator result collection/ordering. Excluded: "
    "server start, warm-up, gc.collect, verification, all file I/O."
)

RAW_FIELDS: tuple[str, ...] = (
    "run_uid",
    "started_at_utc",
    "suite",
    "size",
    "n_pages_spec",
    "site_fingerprint",
    "variant",
    "workers",
    "rep",
    "order_in_rep",
    "wall_s",
    "rows",
    "ok",
    "errors",
    "bytes_total",
    "sum_fetch_s",
    "sum_parse_s",
    "verified",
    "gil_enabled",
    "python_version",
    "per_host_concurrency",
    "parse_mode",
    "parse_workers",
    "pool_startup_s",
    "pool_prestart_s",
    "routes",
    "utilization",
    "imbalance",
    "peak_rss_mb",
    "sum_queue_wait_s",
    "sum_ipc_s",
    "free_threaded_build",
    "bs4_parser",
    "git_commit",
)
SUMMARY_FIELDS: tuple[str, ...] = (
    "suite",
    "size",
    "variant",
    "workers",
    "n",
    "mean_s",
    "std_s",
    "min_s",
    "max_s",
    "cv",
    "t_seq_mean_s",
    "speedup",
    "speedup_std",
    "efficiency",
    "karp_flatt",
    "amdahl_f",
    "amdahl_speedup",
    "verified_all",
)


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------

RunFn = Callable[..., list[CrawlResult]]


# Optional per-run setup, called OUTSIDE the timed region: (workers, stats) ->
# (extra crawl kwargs, cleanup). Used to start a parse pool before timing.
SetupFn = Callable[[int, dict[str, Any]], tuple[dict[str, Any], Callable[[], None]]]


@dataclass(frozen=True)
class Variant:
    name: str
    parallel: bool
    equivalence: str  # EXACT or SET, relative to the serial reference
    description: str
    run: RunFn
    setup: SetupFn | None = None


def _per_host_concurrency(workers: int, spec: SiteSpec) -> int:
    # The streaming frontier caps in-flight requests at hosts * c. Choose the
    # smallest c that does not bind at this p, so the cap does not masquerade
    # as a scalability limit (politeness is studied separately).
    return max(1, math.ceil(workers / spec.effective_hosts))


def _run_seq(
    entries: list[UrlEntry], workers: int, kw: dict[str, Any], spec: SiteSpec, stats: dict[str, Any]
) -> list[CrawlResult]:
    stats["parse_mode"] = "inline"
    return crawl_entries_sequential(entries, frontier_mode="level", **kw)


def _run_threads(
    entries: list[UrlEntry], workers: int, kw: dict[str, Any], spec: SiteSpec, stats: dict[str, Any]
) -> list[CrawlResult]:
    return crawl_entries_parallel(
        entries, max_workers=workers, frontier_mode="level", schedule="dynamic", run_stats=stats, **kw
    )


def _run_threads_streaming(
    entries: list[UrlEntry], workers: int, kw: dict[str, Any], spec: SiteSpec, stats: dict[str, Any]
) -> list[CrawlResult]:
    return crawl_entries_parallel(
        entries,
        max_workers=workers,
        frontier_mode="streaming",
        per_host_concurrency=_per_host_concurrency(workers, spec),
        run_stats=stats,
        **kw,
    )


def _hybrid(parse_mode: str, router: RouterConfig | None = None) -> RunFn:
    def _run(
        entries: list[UrlEntry], workers: int, kw: dict[str, Any], spec: SiteSpec, stats: dict[str, Any]
    ) -> list[CrawlResult]:
        # p fetch threads AND p parse workers: p is the width of both stages.
        return crawl_entries_parallel(
            entries,
            max_workers=workers,
            frontier_mode="level",
            schedule="dynamic",
            parse_mode=parse_mode,
            parse_workers=workers,
            router=router,
            run_stats=stats,
            **kw,
        )

    return _run


def _prestart_process_pool(workers: int, stats: dict[str, Any]) -> tuple[dict[str, Any], Callable[[], None]]:
    pool, startup_ms = start_parse_pool("process", workers)
    stats["pool_prestart_ms"] = startup_ms
    return {"parse_pool": pool}, lambda: pool.shutdown(wait=True)


VARIANTS: dict[str, Variant] = {
    "seq": Variant(
        "seq", False, EXACT, "true sequential crawler (one Session, level BFS)", _run_seq
    ),
    "threads": Variant(
        "threads",
        True,
        EXACT,
        "ThreadPoolExecutor, level-BFS barrier per depth, dynamic schedule, inline parse",
        _run_threads,
    ),
    "threads-streaming": Variant(
        "threads-streaming",
        True,
        SET,
        "ThreadPoolExecutor, Mercator streaming frontier (no level barrier), inline parse",
        _run_threads_streaming,
    ),
    "hybrid-thread": Variant(
        "hybrid-thread",
        True,
        EXACT,
        "p fetch threads -> bounded queue -> p parse THREADS (level BFS); GIL-bound on a GIL build",
        _hybrid("thread"),
    ),
    "hybrid-process": Variant(
        "hybrid-process",
        True,
        EXACT,
        "p fetch threads -> bounded queue -> one warm pool of p parse PROCESSES (level BFS; "
        "pool start-up inside the timed region, also reported as pool_startup_s)",
        _hybrid("process"),
    ),
    "hybrid-process-warm": Variant(
        "hybrid-process-warm",
        True,
        EXACT,
        "as hybrid-process, but the pool is started and warmed BEFORE the timed region "
        "(start-up reported as pool_prestart_s, not included in wall_s)",
        _hybrid("process"),
        setup=_prestart_process_pool,
    ),
    "hybrid-static": Variant(
        "hybrid-static",
        True,
        EXACT,
        "hybrid-process with a static route: pages >= 32 KB to the process pool, the rest inline "
        "(one fixed threshold, no per-page features)",
        _hybrid("process", RouterConfig(mode="static")),
    ),
    "hybrid-adaptive": Variant(
        "hybrid-adaptive",
        True,
        EXACT,
        "hybrid-process with the adaptive router (crawler/router.py): inline / pool / split / render per page",
        _hybrid("process", RouterConfig(mode="adaptive")),
    ),
}
DEFAULT_VARIANTS: tuple[str, ...] = ("seq", "threads", "threads-streaming", "hybrid-process")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def karp_flatt(speedup: float, p: int) -> float | None:
    """Experimentally determined serial fraction e = (1/S - 1/p) / (1 - 1/p)."""
    if p <= 1 or speedup <= 0:
        return None
    return (1.0 / speedup - 1.0 / p) / (1.0 - 1.0 / p)


def amdahl_speedup(f: float, p: int) -> float:
    return 1.0 / (f + (1.0 - f) / p)


def fit_amdahl_f(points: Iterable[tuple[int, float]]) -> float | None:
    """Least-squares serial fraction f from (p, T(p)/T_seq) pairs.

    Amdahl in normalized time: T(p)/T_seq = f + (1 - f)/p, i.e.
        y - 1/p = f * (1 - 1/p),   with y = T(p)/T_seq,
    a one-parameter linear model through the origin in x = 1 - 1/p, so
        f = sum(x * (y - 1/p)) / sum(x^2).
    Points with p = 1 have x = 0 and do not affect f. The estimate is clamped
    to [0, 1]; an unclamped f < 0 would mean super-linear speedup.
    """
    num = 0.0
    den = 0.0
    for p, y in points:
        if p <= 1:
            continue
        x = 1.0 - 1.0 / p
        num += x * (y - 1.0 / p)
        den += x * x
    if den == 0.0:
        return None
    return min(1.0, max(0.0, num / den))


def summarize(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate raw rows into summary rows (one per suite/size/variant/p)."""
    groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["suite"], row["size"], row["variant"], int(row["workers"]))
        groups.setdefault(key, []).append(row)

    seq_stats: dict[tuple[str, str], tuple[float, float]] = {}
    for (suite, size, variant, _p), grp in groups.items():
        if variant == "seq":
            times = [float(r["wall_s"]) for r in grp]
            seq_stats[(suite, size)] = (
                statistics.mean(times),
                statistics.stdev(times) if len(times) > 1 else None,
            )

    summary: list[dict[str, Any]] = []
    for (suite, size, variant, p), grp in sorted(
        groups.items(), key=lambda kv: (kv[0][0], _size_rank(kv[0][1]), kv[0][2] != "seq", kv[0][2], kv[0][3])
    ):
        times = [float(r["wall_s"]) for r in grp]
        mean = statistics.mean(times)
        # Sample std (n-1); undefined (blank) for a single repetition.
        std = statistics.stdev(times) if len(times) > 1 else None
        row: dict[str, Any] = {
            "suite": suite,
            "size": size,
            "variant": variant,
            "workers": p,
            "n": len(times),
            "mean_s": mean,
            "std_s": std,
            "min_s": min(times),
            "max_s": max(times),
            "cv": std / mean if (std is not None and mean > 0) else None,
            "verified_all": all(str(r["verified"]).upper() not in ("FAIL", "FALSE") for r in grp),
        }
        seq = seq_stats.get((suite, size))
        if seq is not None and mean > 0:
            t_seq, sd_seq = seq
            speedup = t_seq / mean
            # First-order (delta-method) spread of the ratio T_seq/T(p),
            # treating the two sets of runs as independent.
            speedup_std = None
            if sd_seq is not None and std is not None and t_seq > 0:
                speedup_std = speedup * math.sqrt((sd_seq / t_seq) ** 2 + (std / mean) ** 2)
            row.update(
                {
                    "t_seq_mean_s": t_seq,
                    "speedup": speedup,
                    "speedup_std": speedup_std,
                    "efficiency": speedup / p,
                    "karp_flatt": karp_flatt(speedup, p),
                }
            )
        summary.append(row)

    # Amdahl fit per (suite, size, variant) over all measured p.
    for (suite, size, variant) in {(r["suite"], r["size"], r["variant"]) for r in summary}:
        if variant == "seq":
            continue
        pts = [
            (r["workers"], r["mean_s"] / r["t_seq_mean_s"])
            for r in summary
            if (r["suite"], r["size"], r["variant"]) == (suite, size, variant)
            and r.get("t_seq_mean_s")
        ]
        f = fit_amdahl_f(pts)
        for r in summary:
            if (r["suite"], r["size"], r["variant"]) == (suite, size, variant) and f is not None:
                r["amdahl_f"] = f
                r["amdahl_speedup"] = amdahl_speedup(f, r["workers"])
    return summary


def _size_rank(size: str) -> tuple[int, str]:
    order = {"tiny": 0, "small": 1, "medium": 2, "large": 3}
    return (order.get(size, 99), size)


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------


def _fmt(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}" if abs(value) < 1e-3 and value != 0 else round(value, 6)
    return value


def read_raw_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_summary(path: Path, summary: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in summary:
            writer.writerow({k: _fmt(row.get(k)) for k in SUMMARY_FIELDS})


class RawRunWriter:
    """Append-only raw_runs.csv writer; flushes every row so crashes lose nothing.

    If an existing file has an older header (fewer columns), it is rewritten
    once with the current header; old rows keep every value and get blanks in
    the new columns. No measurement is altered or dropped.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 0:
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                old_fields = tuple(reader.fieldnames or ())
                old_rows = list(reader)
            if old_fields != RAW_FIELDS:
                missing = [f for f in old_fields if f not in RAW_FIELDS]
                if missing:
                    raise ValueError(f"{path} has unknown columns {missing}; refusing to rewrite")
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
                    writer.writeheader()
                    for row in old_rows:
                        writer.writerow({k: row.get(k, "") for k in RAW_FIELDS})
        new_file = not path.exists() or path.stat().st_size == 0
        self._handle = path.open("a", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=RAW_FIELDS)
        if new_file:
            self._writer.writeheader()
            self._handle.flush()

    def write(self, row: dict[str, Any]) -> None:
        self._writer.writerow({k: _fmt(row.get(k)) for k in RAW_FIELDS})
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


# ---------------------------------------------------------------------------
# Matrix execution
# ---------------------------------------------------------------------------


def _entries_for(site: SyntheticSiteProcess) -> list[UrlEntry]:
    return [UrlEntry(id=i + 1, url=url) for i, url in enumerate(site.seed_urls())]


class _PeakRss:
    """Samples RSS of this process plus all its children every 50 ms (own thread,
    reads only); peak_mb is the highest sum seen. Includes the test server thread."""

    def __init__(self, interval: float = 0.05) -> None:
        self.interval = interval
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="peak-rss", daemon=True)

    def _sample(self) -> None:
        try:
            import psutil

            me = psutil.Process()
            total = me.memory_info().rss
            for child in me.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            self.peak_mb = max(self.peak_mb, total / 1e6)
        except Exception:  # noqa: BLE001 - memory sampling must never break a run
            pass

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self) -> "_PeakRss":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._sample()


def _timed_run(
    variant: Variant,
    entries: list[UrlEntry],
    workers: int,
    kw: dict[str, Any],
    spec: SiteSpec,
    stats: dict[str, Any] | None = None,
) -> tuple[float, list[CrawlResult]]:
    stats = stats if stats is not None else {}
    cleanup: Callable[[], None] = lambda: None
    if variant.setup is not None:  # outside the timed region
        extra, cleanup = variant.setup(workers, stats)
        kw = {**kw, **extra}
    try:
        gc.collect()
        with warnings.catch_warnings(), _PeakRss() as peak:
            warnings.simplefilter("ignore", WorkerOversubscriptionWarning)
            t0 = time.perf_counter()
            results = variant.run(entries, workers, kw, spec, stats)
            t1 = time.perf_counter()
        stats["peak_rss_mb"] = peak.peak_mb
    finally:
        cleanup()
    return t1 - t0, results


def run_matrix(
    *,
    sizes: Sequence[str],
    variants: Sequence[str],
    workers: Sequence[int],
    reps: int,
    out_dir: Path,
    seed: int = DEFAULT_SEED,
    resume: bool = False,
    overwrite: bool = False,
    pages_override: int | None = None,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Run the crawl matrix and write raw_runs.csv / summary.csv / system_info.json."""
    if reps < 1:
        raise ValueError("reps must be >= 1")
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise ValueError(f"unknown variant(s) {unknown}; choose from {sorted(VARIANTS)}")
    if "seq" not in variants:
        raise ValueError("variant 'seq' is required: it is the T_seq baseline for speedup")
    for size in sizes:
        get_preset(size)  # validates

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_runs.csv"
    if raw_path.exists() and raw_path.stat().st_size > 0 and not (resume or overwrite):
        raise FileExistsError(
            f"{raw_path} already holds measurements; pass --resume to continue it "
            f"or --overwrite to replace it (old file is renamed to *.bak)."
        )
    if overwrite and raw_path.exists():
        backup = raw_path.with_suffix(f".{int(time.time())}.bak")
        raw_path.rename(backup)
        log(f"[matrix] previous raw_runs.csv moved to {backup.name}")

    existing = read_raw_rows(raw_path) if resume else []
    sysinfo = write_system_info(
        out_dir / "system_info.json",
        extra={"timed_region": TIMED_REGION},
    )
    meta = {
        "command": sys.argv,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "sizes": list(sizes),
        "variants": {v: VARIANTS[v].description for v in variants},
        "workers": list(workers),
        "reps": reps,
        "seed": seed,
        "pages_override": pages_override,
        "timed_region": TIMED_REGION,
        "presets": {s: _spec_for(s, seed, pages_override).to_dict() for s in sizes},
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    writer = RawRunWriter(raw_path)
    py_version = sysinfo["python_version"]
    gil = gil_enabled()
    try:
        for size in sizes:
            spec = _spec_for(size, seed, pages_override)
            fp = spec.fingerprint()
            done = {
                (r["variant"], int(r["workers"]), int(r["rep"]))
                for r in existing
                if r["size"] == size and r["site_fingerprint"] == fp
            }
            configs: list[tuple[str, int]] = []
            for v in variants:
                if VARIANTS[v].parallel:
                    configs.extend((v, p) for p in workers)
                else:
                    configs.append((v, 1))
            todo_total = sum(
                1 for rep in range(1, reps + 1) for (v, p) in configs if (v, p, rep) not in done
            )
            if todo_total == 0:
                log(f"[matrix] {size}: all {len(configs) * reps} runs already present; skipping")
                continue

            log(f"[matrix] {size}: starting site ({spec.n_pages} pages, fingerprint {fp})")
            with SyntheticSiteProcess(spec) as site:
                entries = _entries_for(site)
                kw = crawl_kwargs_for(spec)
                log(f"[matrix] {size}: site ready in {site.info.get('build_s')} s; "
                    "untimed serial warm-up/reference run")
                _, reference = _timed_run(VARIANTS["seq"], entries, 1, kw, spec)
                ref_digest = {
                    EXACT: results_digest(reference, level=EXACT),
                    SET: results_digest(reference, level=SET),
                }
                for rep in range(1, reps + 1):
                    order = list(configs)
                    random.Random(f"{seed}:{size}:{rep}").shuffle(order)
                    for idx, (vname, p) in enumerate(order, start=1):
                        if (vname, p, rep) in done:
                            continue
                        variant = VARIANTS[vname]
                        started = datetime.now(timezone.utc).isoformat()
                        stats: dict[str, Any] = {}
                        wall, results = _timed_run(variant, entries, p, kw, spec, stats)
                        row = {
                            "run_uid": uuid.uuid4().hex[:12],
                            "started_at_utc": started,
                            "suite": "crawl",
                            "size": size,
                            "n_pages_spec": spec.n_pages,
                            "site_fingerprint": fp,
                            "variant": vname,
                            "workers": p,
                            "rep": rep,
                            "order_in_rep": idx,
                            "wall_s": wall,
                            "rows": len(results),
                            "ok": sum(1 for r in results if not r.error),
                            "errors": sum(1 for r in results if r.error),
                            "bytes_total": sum(r.page_size_bytes for r in results),
                            "sum_fetch_s": sum(r.fetch_ms for r in results) / 1000.0,
                            "sum_parse_s": sum(r.parse_ms for r in results) / 1000.0,
                            "verified": _verify(reference, ref_digest, results, variant),
                            "gil_enabled": gil,
                            "python_version": py_version,
                            "per_host_concurrency": (
                                _per_host_concurrency(p, spec) if vname == "threads-streaming" else ""
                            ),
                            "parse_mode": stats.get("parse_mode", "inline"),
                            "parse_workers": stats.get("parse_workers", p),
                            "pool_startup_s": stats.get("pool_startup_ms", 0.0) / 1000.0,
                            "pool_prestart_s": stats.get("pool_prestart_ms", 0.0) / 1000.0,
                            "routes": ";".join(f"{k}={v}" for k, v in sorted(stats.get("route_counts", {}).items())),
                            "utilization": stats.get("utilization"),
                            "imbalance": stats.get("imbalance"),
                            "peak_rss_mb": round(stats.get("peak_rss_mb", 0.0), 1),
                            "sum_queue_wait_s": stats.get("sum_queue_wait_ms", 0.0) / 1000.0,
                            "sum_ipc_s": stats.get("sum_ipc_ms", 0.0) / 1000.0,
                            "free_threaded_build": sysinfo["free_threaded_build"],
                            "bs4_parser": sysinfo["bs4_parser"],
                            "git_commit": (sysinfo.get("git_commit") or "")[:12]
                            + ("+dirty" if sysinfo.get("git_dirty") else ""),
                        }
                        writer.write(row)
                        del results
                        log(
                            f"[matrix] {size:<6} rep {rep}/{reps} #{idx:<2} {vname:<18} "
                            f"p={p:<2} {wall:8.3f}s rows={row['rows']} verified={row['verified']}"
                        )
    finally:
        writer.close()

    all_rows = read_raw_rows(raw_path)
    summary = summarize(all_rows)
    write_summary(out_dir / "summary.csv", summary)
    log(f"[matrix] wrote {raw_path} ({len(all_rows)} rows) and {out_dir / 'summary.csv'}")
    return summary


def _verify(
    reference: list[CrawlResult],
    ref_digest: dict[str, str],
    results: list[CrawlResult],
    variant: Variant,
) -> str:
    level = variant.equivalence
    if results_digest(results, level=level) == ref_digest[level]:
        return "PASS-" + level
    problems = compare_results(reference, results, level=level, max_report=3)
    print(f"[matrix] VERIFY FAIL ({variant.name}): " + "; ".join(problems), file=sys.stderr)
    return "FAIL"


def _spec_for(size: str, seed: int, pages_override: int | None) -> SiteSpec:
    overrides: dict[str, Any] = {"seed": seed}
    if pages_override is not None:
        overrides["n_pages"] = pages_override
    return get_preset(size, **overrides)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CSC-440 A3 benchmark matrix (serial vs parallel crawl, 3 input sizes)."
    )
    parser.add_argument("--sizes", nargs="+", default=list(DEFAULT_SIZES), choices=sorted(PRESETS))
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS), choices=sorted(VARIANTS))
    parser.add_argument("--workers", nargs="+", type=int, default=list(DEFAULT_WORKERS))
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--pages", type=int, default=None, help="Override page count for every size (quick runs).")
    parser.add_argument("--out", default="results", help="Output directory (default: results/).")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true", help="Append to an existing raw_runs.csv, skipping done runs.")
    group.add_argument("--overwrite", action="store_true", help="Move an existing raw_runs.csv to *.bak and start fresh.")
    parser.add_argument("--summarize-only", action="store_true", help="Recompute summary.csv from raw_runs.csv and exit.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out)
    if args.summarize_only:
        rows = read_raw_rows(out_dir / "raw_runs.csv")
        write_summary(out_dir / "summary.csv", summarize(rows))
        print(f"summary.csv rewritten from {len(rows)} raw rows")
        return 0
    if any(p < 1 for p in args.workers):
        print("worker counts must be >= 1", file=sys.stderr)
        return 2
    try:
        run_matrix(
            sizes=args.sizes,
            variants=args.variants,
            workers=sorted(set(args.workers)),
            reps=args.reps,
            out_dir=out_dir,
            seed=args.seed,
            resume=args.resume,
            overwrite=args.overwrite,
            pages_override=args.pages,
        )
    except (FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
