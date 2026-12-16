"""Benchmark suite comparing sequential vs parallel ThreadPoolExecutor crawlers.

Supports two modes:
- local (default): reproducible cluster of local ThreadingHTTPServer origins
  using HTTP/1.1 persistent connections (keep-alive).
- live: real public HTTP/HTTPS URLs loaded from --urls-file (default
  sample_urls.txt) with DNS/TLS warm-up, shuffled configuration order per
  repetition, robots.txt compliance, and per-host polite delays.

Measures execution time with time.perf_counter(), computes speedup
S(p) = T_seq / T(p) and efficiency E(p) = S(p) / p, records system specs,
saves CSV/JSON outputs, and plots time and speedup vs. worker count.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import statistics
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import psutil

# Ensure matplotlib has a writable config/cache directory in restricted environments.
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from crawler.common import (  # noqa: E402
    DEFAULT_DELAY,
    ABSOLUTE_MAX_WORKERS,
    DEFAULT_MAX_BYTES,
    SCHEDULE_STRATEGIES,
    UrlEntry,
    compute_worker_metrics,
    load_urls,
    write_results_csv,
)
from crawler.parallel import crawl_entries_parallel  # noqa: E402
from crawler.sequential import crawl_entries_sequential  # noqa: E402

URL_COUNTS: tuple[int, ...] = (10, 30, 60, 100)
WORKER_COUNTS: tuple[int, ...] = (1, 2, 4, 8)
MAX_WORKERS_LIMIT: int = ABSOLUTE_MAX_WORKERS
DEFAULT_REPETITIONS: int = 5
DEFAULT_SERVER_LATENCY: float = 0.03
DEFAULT_HOST_COUNT: int = 10
DEFAULT_LOCAL_TIMEOUT: float = 5.0
DEFAULT_LIVE_TIMEOUT: float = 10.0
DEFAULT_LOCAL_DELAY: float = 0.01
SCENARIOS: tuple[str, ...] = ("uniform", "uneven")
UNEVEN_MAX_BYTES: int = 5 * 1024 * 1024


def get_cpu_name() -> str:
    """Return a human-readable CPU model string when available."""
    if platform.system() == "Windows":
        try:
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(value, str) and value.strip():
                    return " ".join(value.split())
        except OSError:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def collect_system_info() -> dict[str, Any]:
    """Collect Python version, OS, CPU, and RAM metadata."""
    total_ram_bytes = psutil.virtual_memory().total
    return {
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "cpu": get_cpu_name(),
        "logical_cores": os.cpu_count(),
        "ram_gb": round(total_ram_bytes / (1024**3), 2),
    }


def validate_worker_counts(worker_counts: Sequence[int]) -> list[int]:
    """Validate worker counts (non-empty, each between 1 and MAX_WORKERS_LIMIT)."""
    if not worker_counts:
        raise ValueError("worker_counts must not be empty")
    validated: list[int] = []
    for workers in worker_counts:
        if workers < 1 or workers > MAX_WORKERS_LIMIT:
            raise ValueError(
                f"worker count {workers} out of range: must be between 1 and {MAX_WORKERS_LIMIT}"
            )
        if workers not in validated:
            validated.append(workers)
    return validated


def _make_benchmark_handler(latency_seconds: float) -> type[BaseHTTPRequestHandler]:
    class BenchmarkHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/robots.txt":
                body = b"User-agent: *\nAllow: /\n"
                content_type = "text/plain; charset=utf-8"
            else:
                if latency_seconds > 0:
                    time.sleep(latency_seconds)
                page_id = self.path.strip("/") or "index"
                body = (
                    f"<!doctype html><html><head><title>Benchmark {page_id}</title></head>"
                    f"<body><h1>{page_id}</h1>"
                    f"<a href='/a'>A</a><a href='/b'>B</a><a href='/c'>C</a>"
                    f"</body></html>"
                ).encode("utf-8")
                content_type = "text/html; charset=utf-8"

            try:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                # Keep HTTP/1.1 persistent connections enabled so requests.Session
                # reuses sockets fairly across both sequential and parallel modes.
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass

    return BenchmarkHandler


class LocalBenchmarkCluster:
    """Pool of local ThreadingHTTPServer instances simulating distinct origins."""

    def __init__(self, host_count: int, latency_seconds: float) -> None:
        self.host_count = host_count
        self.latency_seconds = latency_seconds
        self.servers: list[ThreadingHTTPServer] = []
        self.threads: list[threading.Thread] = []
        self.base_urls: list[str] = []

    def __enter__(self) -> LocalBenchmarkCluster:
        handler_cls = _make_benchmark_handler(self.latency_seconds)
        for _ in range(self.host_count):
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.servers.append(server)
            self.threads.append(thread)
            self.base_urls.append(f"http://127.0.0.1:{port}")
        return self

    def __exit__(self, *args: object) -> None:
        for server in self.servers:
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=2)

    def build_entries(self, count: int) -> list[UrlEntry]:
        return [
            UrlEntry(
                id=idx + 1,
                url=f"{self.base_urls[idx % len(self.base_urls)]}/page/{idx + 1}",
            )
            for idx in range(count)
        ]


def default_output_paths(
    mode: str, scenario: str = "uniform"
) -> tuple[Path, Path, Path]:
    """Return (csv_path, info_path, plot_path) for the given mode and scenario."""
    if scenario == "uneven":
        return (
            Path("benchmark_uneven_results.csv"),
            Path("benchmark_uneven_system_info.json"),
            Path("benchmark_uneven_plot.png"),
        )
    if mode == "live":
        return (
            Path("benchmark_live_results.csv"),
            Path("benchmark_live_system_info.json"),
            Path("benchmark_live_plot.png"),
        )
    return (
        Path("benchmark_results.csv"),
        Path("benchmark_system_info.json"),
        Path("benchmark_plot.png"),
    )


def _build_uneven_payloads() -> dict[str, bytes]:
    """Pre-build realistic ~5 KB, ~200 KB, and ~3 MB HTML payloads in memory once."""
    small_p = b"<p>Compact static article paragraph for fast crawl latency baseline.</p>"
    small_body = (
        b"<!doctype html><html><head><title>Small Page</title></head><body>"
        b"<h1>Small</h1>"
        + (small_p * 65)
        + b"<a href='/a'>A</a><a href='/b'>B</a></body></html>"
    )

    med_p = b"<p>" + (b"Medium payload HTML content block for parser timing. " * 12) + b"</p>"
    med_body = (
        b"<!doctype html><html><head><title>Medium Page</title></head><body>"
        b"<h1>Medium</h1>"
        + (med_p * 320)
        + b"<a href='/a'>A</a><a href='/b'>B</a></body></html>"
    )

    big_p = b"<p>" + (b"Large payload HTML block simulating rich documentation page. " * 20) + b"</p>"
    big_body = (
        b"<!doctype html><html><head><title>Large Page</title></head><body>"
        b"<h1>Large</h1>"
        + (big_p * 2550)
        + b"<a href='/a'>A</a><a href='/b'>B</a></body></html>"
    )
    return {"small": small_body, "medium": med_body, "big": big_body}


def _make_uneven_handler(payloads: dict[str, bytes]) -> type[BaseHTTPRequestHandler]:
    class UnevenHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/robots.txt":
                body = b"User-agent: *\nAllow: /\n"
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    pass
                return

            if self.path.startswith("/big/"):
                body = payloads["big"]
                chunk_size = 65536
                chunk_delay = 0.015  # ~4.3 MB/s throttled bandwidth
            elif self.path.startswith("/medium/"):
                body = payloads["medium"]
                chunk_size = 32768
                chunk_delay = 0.010  # ~3.2 MB/s throttled bandwidth
            else:
                body = payloads["small"]
                chunk_size = len(body)
                chunk_delay = 0.012

            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                offset = 0
                while offset < len(body):
                    time.sleep(chunk_delay)
                    end = min(offset + chunk_size, len(body))
                    self.wfile.write(body[offset:end])
                    offset = end
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass

    return UnevenHandler


class UnevenBenchmarkCluster:
    """Cluster of 10 local servers serving 80% ~5KB, 15% ~200KB, 5% ~3MB pages."""

    def __init__(self, host_count: int = DEFAULT_HOST_COUNT) -> None:
        self.host_count = host_count
        self.payloads = _build_uneven_payloads()
        self.servers: list[ThreadingHTTPServer] = []
        self.threads: list[threading.Thread] = []
        self.base_urls: list[str] = []

    def __enter__(self) -> UnevenBenchmarkCluster:
        handler_cls = _make_uneven_handler(self.payloads)
        for _ in range(self.host_count):
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.servers.append(server)
            self.threads.append(thread)
            self.base_urls.append(f"http://127.0.0.1:{port}")
        return self

    def __exit__(self, *args: object) -> None:
        for server in self.servers:
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=2)

    def build_entries_and_hints(self) -> tuple[list[UrlEntry], dict[str, int]]:
        # 40 URLs: 32 small (80%), 6 medium (15%), 2 big (5%) placed near tail.
        categories = (
            ["small"] * 22
            + ["medium", "small", "medium", "small", "medium", "small", "medium", "small", "medium", "small"]
            + ["small", "small", "medium", "big", "small", "small", "small", "big"]
        )
        entries: list[UrlEntry] = []
        size_hints: dict[str, int] = {}
        for idx, cat in enumerate(categories):
            url = f"{self.base_urls[idx % len(self.base_urls)]}/{cat}/{idx + 1}"
            entries.append(UrlEntry(id=idx + 1, url=url))
            size_hints[url] = len(self.payloads[cat])
        return entries, size_hints


def _run_single_timed_crawl(
    entries: Sequence[UrlEntry],
    crawl_csv: Path,
    *,
    mode_key: str,
    workers: int,
    timeout: float,
    min_delay: float,
) -> tuple[float, int, int]:
    """Run one timed crawl (including CSV write) and return (elapsed, ok, err)."""
    start = time.perf_counter()
    if mode_key == "sequential":
        results = crawl_entries_sequential(
            entries,
            timeout=timeout,
            min_delay=min_delay,
            respect_robots=True,
        )
    else:
        results = crawl_entries_parallel(
            entries,
            max_workers=workers,
            timeout=timeout,
            min_delay=min_delay,
            respect_robots=True,
        )
    write_results_csv(crawl_csv, results)
    elapsed = time.perf_counter() - start
    succeeded = sum(1 for item in results if not item.error)
    failed = len(results) - succeeded
    return elapsed, succeeded, failed


def _benchmark_entry_groups(
    size_to_entries: dict[int, list[UrlEntry]],
    *,
    worker_counts: Sequence[int],
    repetitions: int,
    timeout: float,
    min_delay: float,
) -> list[dict[str, Any]]:
    """Run warmed-up, order-alternated benchmarks across all URL sizes."""
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        for count, entries in size_to_entries.items():
            crawl_csv = tmp_path / f"results_{count}.csv"

            # Untimed warm-up (DNS/TLS/imports/local socket buffers) before timing
            # so the first timed configuration never absorbs cold-start bias.
            warmup_workers = min(max(worker_counts), max(1, len(entries)))
            _ = crawl_entries_parallel(
                entries,
                max_workers=warmup_workers,
                timeout=timeout,
                min_delay=min_delay,
                respect_robots=True,
            )

            configs: list[tuple[str, int]] = [("sequential", 1)] + [
                ("parallel", w) for w in worker_counts
            ]
            timings: dict[tuple[str, int], list[float]] = {cfg: [] for cfg in configs}
            success_counts: dict[tuple[str, int], list[int]] = {
                cfg: [] for cfg in configs
            }
            error_counts: dict[tuple[str, int], list[int]] = {
                cfg: [] for cfg in configs
            }

            rng = random.Random(42 + count)
            for _ in range(repetitions):
                round_order = list(configs)
                rng.shuffle(round_order)
                for mode_key, workers in round_order:
                    elapsed, ok_cnt, err_cnt = _run_single_timed_crawl(
                        entries,
                        crawl_csv,
                        mode_key=mode_key,
                        workers=workers,
                        timeout=timeout,
                        min_delay=min_delay,
                    )
                    timings[(mode_key, workers)].append(elapsed)
                    success_counts[(mode_key, workers)].append(ok_cnt)
                    error_counts[(mode_key, workers)].append(err_cnt)

            seq_times = timings[("sequential", 1)]
            seq_avg = statistics.mean(seq_times)
            seq_std = statistics.stdev(seq_times) if len(seq_times) > 1 else 0.0
            seq_ok_avg = statistics.mean(success_counts[("sequential", 1)])
            seq_err_avg = statistics.mean(error_counts[("sequential", 1)])

            rows.append(
                {
                    "url_count": count,
                    "mode": "sequential",
                    "workers": 1,
                    "repetitions": repetitions,
                    "avg_time_s": round(seq_avg, 6),
                    "min_time_s": round(min(seq_times), 6),
                    "max_time_s": round(max(seq_times), 6),
                    "std_time_s": round(seq_std, 6),
                    "speedup": 1.0,
                    "efficiency": 1.0,
                    "speedup_vs_1_worker": 1.0,
                    "avg_success": round(seq_ok_avg, 2),
                    "avg_errors": round(seq_err_avg, 2),
                }
            )
            print(
                f"[{count:3d} URLs] sequential   avg={seq_avg:.4f}s "
                f"std={seq_std:.4f}s ok={seq_ok_avg:.1f}/{count} err={seq_err_avg:.1f}"
            )

            t1_parallel = (
                statistics.mean(timings[("parallel", 1)])
                if ("parallel", 1) in timings
                else seq_avg
            )

            for workers in worker_counts:
                par_times = timings[("parallel", workers)]
                par_avg = statistics.mean(par_times)
                par_std = statistics.stdev(par_times) if len(par_times) > 1 else 0.0
                par_ok_avg = statistics.mean(success_counts[("parallel", workers)])
                par_err_avg = statistics.mean(error_counts[("parallel", workers)])

                speedup = seq_avg / par_avg
                efficiency = speedup / workers
                speedup_vs_1_worker = t1_parallel / par_avg

                rows.append(
                    {
                        "url_count": count,
                        "mode": "parallel",
                        "workers": workers,
                        "repetitions": repetitions,
                        "avg_time_s": round(par_avg, 6),
                        "min_time_s": round(min(par_times), 6),
                        "max_time_s": round(max(par_times), 6),
                        "std_time_s": round(par_std, 6),
                        "speedup": round(speedup, 4),
                        "efficiency": round(efficiency, 4),
                        "speedup_vs_1_worker": round(speedup_vs_1_worker, 4),
                        "avg_success": round(par_ok_avg, 2),
                        "avg_errors": round(par_err_avg, 2),
                    }
                )
                print(
                    f"[{count:3d} URLs] workers={workers:<4d} "
                    f"avg={par_avg:.4f}s std={par_std:.4f}s "
                    f"S({workers})={speedup:.2f}x E({workers})={efficiency:.2%} "
                    f"ok={par_ok_avg:.1f}/{count} err={par_err_avg:.1f}"
                )

    return rows


def run_benchmarks(
    *,
    mode: str = "local",
    scenario: str = "uniform",
    urls_file: str | Path = Path("sample_urls.txt"),
    url_counts: Sequence[int] = URL_COUNTS,
    worker_counts: Sequence[int] = WORKER_COUNTS,
    repetitions: int = DEFAULT_REPETITIONS,
    server_latency: float = DEFAULT_SERVER_LATENCY,
    host_count: int = DEFAULT_HOST_COUNT,
    min_delay: float | None = None,
    timeout: float | None = None,
    output_csv: Path | None = None,
    output_info: Path | None = None,
    output_plot: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run benchmarks in 'local' or 'live' mode ('uniform' or 'uneven' scenario)."""
    if mode not in {"local", "live"}:
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'local' or 'live')")
    if scenario not in SCENARIOS:
        raise ValueError(f"Unsupported scenario: {scenario!r} (expected {SCENARIOS})")
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")

    validated_workers = validate_worker_counts(worker_counts)
    default_csv, default_info, default_plot = default_output_paths(mode, scenario)
    csv_path = output_csv if output_csv is not None else default_csv
    info_path = output_info if output_info is not None else default_info
    plot_path = output_plot if output_plot is not None else default_plot

    effective_timeout = (
        timeout
        if timeout is not None
        else (DEFAULT_LIVE_TIMEOUT if mode == "live" else DEFAULT_LOCAL_TIMEOUT)
    )
    effective_delay = (
        min_delay
        if min_delay is not None
        else (DEFAULT_DELAY if mode == "live" else DEFAULT_LOCAL_DELAY)
    )

    if scenario == "uneven":
        return _run_uneven_benchmark(
            worker_counts=validated_workers,
            repetitions=repetitions,
            host_count=host_count,
            timeout=effective_timeout,
            min_delay=effective_delay,
            output_csv=csv_path,
            output_info=info_path,
            output_plot=plot_path,
        )

    system_info = collect_system_info()
    active_sizes: list[int] = []

    if mode == "local":
        active_sizes = [s for s in url_counts if s > 0]
        with LocalBenchmarkCluster(host_count, server_latency) as cluster:
            size_to_entries = {
                count: cluster.build_entries(count) for count in active_sizes
            }
            rows = _benchmark_entry_groups(
                size_to_entries,
                worker_counts=validated_workers,
                repetitions=repetitions,
                timeout=effective_timeout,
                min_delay=effective_delay,
            )
    else:
        all_entries = load_urls(urls_file)
        available = len(all_entries)
        size_to_entries = {}
        for count in url_counts:
            if count <= 0:
                continue
            if count > available:
                print(
                    f"WARNING: Skipping size {count}: only {available} unique URL(s) "
                    f"available in {urls_file}."
                )
                continue
            active_sizes.append(count)
            size_to_entries[count] = all_entries[:count]

        if not size_to_entries:
            raise ValueError(
                f"No requested sizes ({list(url_counts)}) fit within {available} "
                f"available URLs in {urls_file}."
            )

        rows = _benchmark_entry_groups(
            size_to_entries,
            worker_counts=validated_workers,
            repetitions=repetitions,
            timeout=effective_timeout,
            min_delay=effective_delay,
        )

    _write_benchmark_csv(csv_path, rows)
    _write_system_info(
        info_path,
        system_info,
        mode=mode,
        scenario="uniform",
        active_sizes=active_sizes,
        worker_counts=validated_workers,
        repetitions=repetitions,
        timeout=effective_timeout,
        min_delay=effective_delay,
        server_latency=server_latency if mode == "local" else None,
        host_count=host_count if mode == "local" else None,
        urls_file=str(urls_file) if mode == "live" else None,
    )
    _plot_results(plot_path, rows, active_sizes, validated_workers, system_info, mode)

    return system_info, rows


def _run_uneven_benchmark(
    *,
    worker_counts: Sequence[int],
    repetitions: int,
    host_count: int,
    timeout: float,
    min_delay: float,
    output_csv: Path,
    output_info: Path,
    output_plot: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run uneven page-size benchmark comparing static-chunks, dynamic, and largest-first."""
    system_info = collect_system_info()
    rows: list[dict[str, Any]] = []
    size_split_samples: dict[str, list[tuple[float, float]]] = {
        "small (~5 KB)": [],
        "medium (~200 KB)": [],
        "big (~3 MB)": [],
    }

    with UnevenBenchmarkCluster(host_count=host_count) as cluster, tempfile.TemporaryDirectory() as td:
        entries, size_hints = cluster.build_entries_and_hints()
        crawl_csv = Path(td) / "uneven_crawl.csv"

        # Untimed warm-up across all 40 uneven URLs
        _ = crawl_entries_parallel(
            entries,
            max_workers=min(max(worker_counts), len(entries)),
            timeout=timeout,
            min_delay=min_delay,
            respect_robots=True,
            max_bytes=UNEVEN_MAX_BYTES,
        )

        configs: list[tuple[str, str, int]] = [("sequential", "sequential", 1)]
        for sched in SCHEDULE_STRATEGIES:
            for workers in worker_counts:
                configs.append(("parallel", sched, workers))

        timings: dict[tuple[str, str, int], list[float]] = {c: [] for c in configs}
        utils: dict[tuple[str, str, int], list[float]] = {c: [] for c in configs}
        imbalances: dict[tuple[str, str, int], list[float]] = {c: [] for c in configs}
        fetch_totals: dict[tuple[str, str, int], list[float]] = {c: [] for c in configs}
        parse_totals: dict[tuple[str, str, int], list[float]] = {c: [] for c in configs}

        rng = random.Random(101)
        for _ in range(repetitions):
            round_order = list(configs)
            rng.shuffle(round_order)
            for mode_key, sched, workers in round_order:
                start = time.perf_counter()
                if mode_key == "sequential":
                    res = crawl_entries_sequential(
                        entries,
                        timeout=timeout,
                        min_delay=min_delay,
                        respect_robots=True,
                        max_bytes=UNEVEN_MAX_BYTES,
                    )
                    for item in res:
                        if "/big/" in item.url:
                            size_split_samples["big (~3 MB)"].append((item.fetch_ms, item.parse_ms))
                        elif "/medium/" in item.url:
                            size_split_samples["medium (~200 KB)"].append((item.fetch_ms, item.parse_ms))
                        else:
                            size_split_samples["small (~5 KB)"].append((item.fetch_ms, item.parse_ms))
                else:
                    res = crawl_entries_parallel(
                        entries,
                        max_workers=workers,
                        timeout=timeout,
                        min_delay=min_delay,
                        respect_robots=True,
                        max_bytes=UNEVEN_MAX_BYTES,
                        schedule=sched,
                        size_hints=size_hints if sched == "largest-first" else None,
                    )
                write_results_csv(crawl_csv, res)
                elapsed = time.perf_counter() - start
                metrics = compute_worker_metrics(res, elapsed, workers)

                cfg = (mode_key, sched, workers)
                timings[cfg].append(elapsed)
                utils[cfg].append(float(metrics["utilization"]))
                imbalances[cfg].append(float(metrics["imbalance"]))
                fetch_totals[cfg].append(sum(r.fetch_ms for r in res))
                parse_totals[cfg].append(sum(r.parse_ms for r in res))

        seq_cfg = ("sequential", "sequential", 1)
        seq_avg = statistics.mean(timings[seq_cfg])
        seq_std = statistics.stdev(timings[seq_cfg]) if repetitions > 1 else 0.0
        seq_fetch = statistics.mean(fetch_totals[seq_cfg])
        seq_parse = statistics.mean(parse_totals[seq_cfg])
        rows.append(
            {
                "schedule": "sequential",
                "workers": 1,
                "url_count": len(entries),
                "repetitions": repetitions,
                "avg_time_s": round(seq_avg, 6),
                "std_time_s": round(seq_std, 6),
                "speedup": 1.0,
                "efficiency": 1.0,
                "utilization": round(statistics.mean(utils[seq_cfg]), 4),
                "imbalance": round(statistics.mean(imbalances[seq_cfg]), 4),
                "avg_fetch_ms": round(seq_fetch, 2),
                "avg_parse_ms": round(seq_parse, 2),
                "parse_share_pct": round(seq_parse / max(1e-9, seq_fetch + seq_parse) * 100.0, 2),
            }
        )
        print(
            f"[uneven 40 URLs] sequential    avg={seq_avg:.4f}s std={seq_std:.4f}s "
            f"fetch={seq_fetch:.1f}ms parse={seq_parse:.1f}ms"
        )

        for sched in SCHEDULE_STRATEGIES:
            for workers in worker_counts:
                cfg = ("parallel", sched, workers)
                avg_t = statistics.mean(timings[cfg])
                std_t = statistics.stdev(timings[cfg]) if repetitions > 1 else 0.0
                speedup = seq_avg / avg_t
                efficiency = speedup / workers
                util = statistics.mean(utils[cfg])
                imb = statistics.mean(imbalances[cfg])
                f_ms = statistics.mean(fetch_totals[cfg])
                p_ms = statistics.mean(parse_totals[cfg])
                rows.append(
                    {
                        "schedule": sched,
                        "workers": workers,
                        "url_count": len(entries),
                        "repetitions": repetitions,
                        "avg_time_s": round(avg_t, 6),
                        "std_time_s": round(std_t, 6),
                        "speedup": round(speedup, 4),
                        "efficiency": round(efficiency, 4),
                        "utilization": round(util, 4),
                        "imbalance": round(imb, 4),
                        "avg_fetch_ms": round(f_ms, 2),
                        "avg_parse_ms": round(p_ms, 2),
                        "parse_share_pct": round(p_ms / max(1e-9, f_ms + p_ms) * 100.0, 2),
                    }
                )
                print(
                    f"[uneven 40 URLs] {sched:<13s} p={workers} avg={avg_t:.4f}s "
                    f"std={std_t:.4f}s S={speedup:.2f}x util={util:.1%} "
                    f"imb={imb:.2f}x fetch={f_ms:.1f}ms parse={p_ms:.1f}ms"
                )

    fetch_parse_split = {}
    print("\n=== Fetch vs. Parse Time Split (Sequential Full Extraction) ===")
    for label, samples in size_split_samples.items():
        if not samples:
            continue
        mean_f = statistics.mean(s[0] for s in samples)
        mean_p = statistics.mean(s[1] for s in samples)
        share = mean_p / max(1e-9, mean_f + mean_p) * 100.0
        fetch_parse_split[label] = {
            "samples": len(samples),
            "avg_fetch_ms": round(mean_f, 2),
            "avg_parse_ms": round(mean_p, 2),
            "parse_share_pct": round(share, 2),
        }
        print(
            f"  {label:<18s}: fetch={mean_f:7.2f}ms, parse={mean_p:7.2f}ms ({share:5.1f}% parse)"
        )

    uneven_fields = [
        "schedule",
        "workers",
        "url_count",
        "repetitions",
        "avg_time_s",
        "std_time_s",
        "speedup",
        "efficiency",
        "utilization",
        "imbalance",
        "avg_fetch_ms",
        "avg_parse_ms",
        "parse_share_pct",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=uneven_fields)
        writer.writeheader()
        writer.writerows(rows)

    _write_system_info(
        output_info,
        system_info,
        mode="local",
        scenario="uneven",
        active_sizes=[40],
        worker_counts=worker_counts,
        repetitions=repetitions,
        timeout=timeout,
        min_delay=min_delay,
        server_latency=None,
        host_count=host_count,
        urls_file=None,
        extra={"fetch_vs_parse_by_size": fetch_parse_split, "payload_mix": "80% ~5KB, 15% ~200KB, 5% ~3MB"},
    )
    _plot_uneven_results(output_plot, rows, worker_counts, system_info)
    return system_info, rows


def _write_benchmark_csv(output_csv: Path, rows: Sequence[dict[str, Any]]) -> None:
    fieldnames = [
        "url_count",
        "mode",
        "workers",
        "repetitions",
        "avg_time_s",
        "min_time_s",
        "max_time_s",
        "std_time_s",
        "speedup",
        "efficiency",
        "speedup_vs_1_worker",
        "avg_success",
        "avg_errors",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_system_info(
    output_info: Path,
    system_info: dict[str, Any],
    *,
    mode: str,
    scenario: str = "uniform",
    active_sizes: Sequence[int],
    worker_counts: Sequence[int],
    repetitions: int,
    timeout: float,
    min_delay: float,
    server_latency: float | None,
    host_count: int | None,
    urls_file: str | None,
    extra: dict[str, Any] | None = None,
) -> None:
    config: dict[str, Any] = {
        "benchmark_mode": mode,
        "scenario": scenario,
        "url_counts": list(active_sizes),
        "worker_counts": list(worker_counts),
        "repetitions": repetitions,
        "timeout_s": timeout,
        "min_delay_s": min_delay,
        "respect_robots": True,
    }
    if mode == "local":
        config["simulated_host_count"] = host_count
        if server_latency is not None:
            config["simulated_server_latency_s"] = server_latency
    else:
        config["urls_file"] = urls_file
    if extra:
        config.update(extra)

    payload = {
        "system": system_info,
        "benchmark_config": config,
    }
    output_info.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _plot_uneven_results(
    output_plot: Path,
    rows: Sequence[dict[str, Any]],
    worker_counts: Sequence[int],
    system_info: dict[str, Any],
) -> None:
    fig, (ax_time, ax_speedup, ax_imb) = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)

    seq_row = next(r for r in rows if r["schedule"] == "sequential")
    ax_time.hlines(
        seq_row["avg_time_s"],
        xmin=min(worker_counts),
        xmax=max(worker_counts),
        colors="gray",
        linestyles=":",
        label=f"Sequential ({seq_row['avg_time_s']:.2f}s)",
    )

    for sched, marker in (("static-chunks", "^"), ("dynamic", "o"), ("largest-first", "s")):
        s_rows = [r for r in rows if r["schedule"] == sched]
        xs = [r["workers"] for r in s_rows]
        ax_time.plot(xs, [r["avg_time_s"] for r in s_rows], marker=marker, linewidth=2, label=sched)
        ax_speedup.plot(xs, [r["speedup"] for r in s_rows], marker=marker, linewidth=2, label=sched)
        ax_imb.plot(xs, [r["imbalance"] for r in s_rows], marker=marker, linewidth=2, label=sched)

    ax_speedup.plot(
        list(worker_counts),
        list(worker_counts),
        linestyle="--",
        color="gray",
        linewidth=1.3,
        label="Ideal S(p) = p",
    )

    ax_time.set_title("Execution Time vs. Workers")
    ax_time.set_xlabel("Workers (p)")
    ax_time.set_ylabel("Average Time (s)")
    ax_time.set_xticks(list(worker_counts))
    ax_time.grid(True, linestyle="--", alpha=0.4)
    ax_time.legend()

    ax_speedup.set_title("Speedup S(p) = T_seq / T(p)")
    ax_speedup.set_xlabel("Workers (p)")
    ax_speedup.set_ylabel("Speedup S(p)")
    ax_speedup.set_xticks(list(worker_counts))
    ax_speedup.grid(True, linestyle="--", alpha=0.4)
    ax_speedup.legend()

    ax_imb.set_title("Load Imbalance (max / mean busy)")
    ax_imb.set_xlabel("Workers (p)")
    ax_imb.set_ylabel("Imbalance Ratio (lower is better)")
    ax_imb.set_xticks(list(worker_counts))
    ax_imb.grid(True, linestyle="--", alpha=0.4)
    ax_imb.legend()

    fig.suptitle(
        f"CSC-440 Parallel Web Crawler — LOCAL simulated servers - uneven page sizes | "
        f"Python {system_info['python_version']} | {system_info['cpu']} | {system_info['ram_gb']} GiB RAM",
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output_plot)
    plt.close(fig)


def _plot_results(
    output_plot: Path,
    rows: Sequence[dict[str, Any]],
    url_counts: Sequence[int],
    worker_counts: Sequence[int],
    system_info: dict[str, Any],
    mode: str,
) -> None:
    fig, (ax_time, ax_speedup) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    for count in url_counts:
        par_rows = [
            r for r in rows if r["url_count"] == count and r["mode"] == "parallel"
        ]
        seq_row = next(
            r for r in rows if r["url_count"] == count and r["mode"] == "sequential"
        )
        xs = [r["workers"] for r in par_rows]
        ys_time = [r["avg_time_s"] for r in par_rows]
        ys_speedup = [r["speedup"] for r in par_rows]

        line = ax_time.plot(xs, ys_time, marker="o", linewidth=2, label=f"{count} URLs")[0]
        ax_time.hlines(
            seq_row["avg_time_s"],
            xmin=min(worker_counts),
            xmax=max(worker_counts),
            colors=line.get_color(),
            linestyles=":",
            alpha=0.55,
        )
        ax_speedup.plot(xs, ys_speedup, marker="s", linewidth=2, label=f"{count} URLs")

    ax_speedup.plot(
        list(worker_counts),
        list(worker_counts),
        linestyle="--",
        color="gray",
        linewidth=1.5,
        label="Ideal S(p) = p",
    )

    mode_label = "LIVE internet" if mode == "live" else "LOCAL simulated servers"
    ax_time.set_title(f"Execution Time vs. Workers ({mode_label})")
    ax_time.set_xlabel("Workers (p)  [dotted = sequential baseline]")
    ax_time.set_ylabel("Average Time (seconds)")
    ax_time.set_xticks(list(worker_counts))
    ax_time.grid(True, linestyle="--", alpha=0.4)
    ax_time.legend()

    ax_speedup.set_title(f"Speedup S(p) = T_seq / T(p) ({mode_label})")
    ax_speedup.set_xlabel("Workers (p)")
    ax_speedup.set_ylabel("Speedup S(p)")
    ax_speedup.set_xticks(list(worker_counts))
    ax_speedup.grid(True, linestyle="--", alpha=0.4)
    ax_speedup.legend()

    fig.suptitle(
        f"CSC-440 Parallel Web Crawler Benchmark — {mode_label} | "
        f"Python {system_info['python_version']} | {system_info['os']} | "
        f"{system_info['cpu']} | {system_info['ram_gb']} GiB RAM",
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_plot)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for benchmark.py."""
    parser = argparse.ArgumentParser(description="Run CSC-440 web crawler benchmarks.")
    parser.add_argument(
        "--mode",
        choices=["local", "live"],
        default="local",
        help="Benchmark against local simulated servers (default) or live internet URLs.",
    )
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS),
        default="uniform",
        help="Local workload scenario: 'uniform' (default) or 'uneven' (mixed sizes).",
    )
    parser.add_argument(
        "--urls-file",
        default="sample_urls.txt",
        help="Input URL file used in --mode live (default: sample_urls.txt).",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=list(URL_COUNTS),
        help="URL batch sizes to benchmark (default: 10 30 60 100).",
    )
    parser.add_argument(
        "--workers",
        nargs="+",
        type=int,
        default=list(WORKER_COUNTS),
        help=f"Worker counts to benchmark, max {MAX_WORKERS_LIMIT} (default: 1 2 4 8).",
    )
    parser.add_argument(
        "--reps",
        "--repetitions",
        dest="reps",
        type=int,
        default=DEFAULT_REPETITIONS,
        help=f"Repetitions per configuration (default: {DEFAULT_REPETITIONS}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=(
            f"Per-request timeout in seconds (default: {DEFAULT_LOCAL_TIMEOUT} local, "
            f"{DEFAULT_LIVE_TIMEOUT} live)."
        ),
    )
    parser.add_argument(
        "--latency",
        type=float,
        default=DEFAULT_SERVER_LATENCY,
        help=f"Simulated server latency in local mode (default: {DEFAULT_SERVER_LATENCY}s).",
    )
    parser.add_argument(
        "--hosts",
        type=int,
        default=DEFAULT_HOST_COUNT,
        help=f"Simulated origin server count in local mode (default: {DEFAULT_HOST_COUNT}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        validate_worker_counts(args.workers)
    except ValueError as exc:
        parser.error(str(exc))

    system_info = collect_system_info()
    print("=== System Environment ===")
    for key, val in system_info.items():
        print(f"  {key}: {val}")
    print(
        f"\n=== Running Benchmarks ({args.mode.upper()} mode, {args.scenario} scenario) ==="
    )

    run_benchmarks(
        mode=args.mode,
        scenario=args.scenario,
        urls_file=args.urls_file,
        url_counts=args.sizes,
        worker_counts=args.workers,
        repetitions=args.reps,
        server_latency=args.latency,
        host_count=args.hosts,
        timeout=args.timeout,
    )

    csv_path, info_path, plot_path = default_output_paths(args.mode, args.scenario)
    print(f"\nSaved {csv_path}, {info_path}, and {plot_path}.")


if __name__ == "__main__":
    main()
