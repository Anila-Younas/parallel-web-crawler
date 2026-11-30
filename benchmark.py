"""Benchmark suite comparing sequential vs parallel ThreadPoolExecutor crawlers.

Measures execution time with time.perf_counter() across 10, 30, 60, and 100 URLs
for sequential baseline and 1, 2, 4, and 8 worker threads (5 repetitions each).
Computes average times, speedup S(p) = T(1) / T(p), and efficiency E(p) = S(p) / p,
saves metrics to CSV/JSON, records system specs, and plots time vs workers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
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

from crawler.parallel import crawl_parallel  # noqa: E402
from crawler.sequential import crawl_sequential  # noqa: E402

URL_COUNTS: tuple[int, ...] = (10, 30, 60, 100)
WORKER_COUNTS: tuple[int, ...] = (1, 2, 4, 8)
DEFAULT_REPETITIONS: int = 5
DEFAULT_SERVER_LATENCY: float = 0.025
DEFAULT_HOST_COUNT: int = 10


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
                self.send_header("Connection", "close")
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

    def build_urls(self, count: int) -> list[str]:
        return [
            f"{self.base_urls[idx % len(self.base_urls)]}/page/{idx + 1}"
            for idx in range(count)
        ]


def run_benchmarks(
    *,
    url_counts: Sequence[int] = URL_COUNTS,
    worker_counts: Sequence[int] = WORKER_COUNTS,
    repetitions: int = DEFAULT_REPETITIONS,
    server_latency: float = DEFAULT_SERVER_LATENCY,
    host_count: int = DEFAULT_HOST_COUNT,
    min_delay: float = 0.01,
    timeout: float = 5.0,
    output_csv: Path = Path("benchmark_results.csv"),
    output_info: Path = Path("benchmark_system_info.json"),
    output_plot: Path = Path("benchmark_plot.png"),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run all benchmark configurations and write CSV, JSON, and PNG plot."""
    system_info = collect_system_info()
    rows: list[dict[str, Any]] = []

    with (
        LocalBenchmarkCluster(host_count, server_latency) as cluster,
        tempfile.TemporaryDirectory() as tmp_dir,
    ):
        tmp_path = Path(tmp_dir)

        for count in url_counts:
            urls_file = tmp_path / f"urls_{count}.txt"
            urls_file.write_text(
                "\n".join(cluster.build_urls(count)) + "\n", encoding="utf-8"
            )
            crawl_csv = tmp_path / f"results_{count}.csv"

            # Sequential baseline
            seq_times: list[float] = []
            for _ in range(repetitions):
                start = time.perf_counter()
                crawl_sequential(
                    urls_file,
                    crawl_csv,
                    timeout=timeout,
                    min_delay=min_delay,
                    respect_robots=True,
                )
                seq_times.append(time.perf_counter() - start)

            seq_avg = statistics.mean(seq_times)
            seq_std = statistics.stdev(seq_times) if len(seq_times) > 1 else 0.0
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
                }
            )
            print(f"[{count:3d} URLs] sequential   avg={seq_avg:.4f}s")

            # Parallel configurations (1, 2, 4, 8 workers)
            t1_parallel: float | None = None
            for workers in worker_counts:
                par_times: list[float] = []
                for _ in range(repetitions):
                    start = time.perf_counter()
                    crawl_parallel(
                        urls_file,
                        crawl_csv,
                        max_workers=workers,
                        timeout=timeout,
                        min_delay=min_delay,
                        respect_robots=True,
                    )
                    par_times.append(time.perf_counter() - start)

                par_avg = statistics.mean(par_times)
                par_std = statistics.stdev(par_times) if len(par_times) > 1 else 0.0
                if workers == 1:
                    t1_parallel = par_avg

                # Per Assignment 1 Section 7, S(p) = T(1) / T(p) where T(1) is
                # the true sequential baseline, with 1-worker speedup also kept.
                speedup = seq_avg / par_avg
                efficiency = speedup / workers
                baseline_pool = t1_parallel if t1_parallel is not None else seq_avg
                speedup_vs_1_worker = baseline_pool / par_avg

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
                    }
                )
                print(
                    f"[{count:3d} URLs] workers={workers:<4d} "
                    f"avg={par_avg:.4f}s  S({workers})={speedup:.2f}x  "
                    f"E({workers})={efficiency:.2%}"
                )

    _write_benchmark_csv(output_csv, rows)
    _write_system_info(output_info, system_info, repetitions, server_latency, host_count)
    _plot_results(output_plot, rows, url_counts, worker_counts, system_info)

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
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_system_info(
    output_info: Path,
    system_info: dict[str, Any],
    repetitions: int,
    server_latency: float,
    host_count: int,
) -> None:
    payload = {
        "system": system_info,
        "benchmark_config": {
            "url_counts": list(URL_COUNTS),
            "worker_counts": list(WORKER_COUNTS),
            "repetitions": repetitions,
            "simulated_host_count": host_count,
            "simulated_server_latency_s": server_latency,
        },
    }
    output_info.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _plot_results(
    output_plot: Path,
    rows: Sequence[dict[str, Any]],
    url_counts: Sequence[int],
    worker_counts: Sequence[int],
    system_info: dict[str, Any],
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

    ax_time.set_title("Execution Time vs. Worker Count")
    ax_time.set_xlabel("Workers (p)  [dotted = sequential baseline]")
    ax_time.set_ylabel("Average Time (seconds)")
    ax_time.set_xticks(list(worker_counts))
    ax_time.grid(True, linestyle="--", alpha=0.4)
    ax_time.legend()

    ax_speedup.set_title("Speedup S(p) = T_seq / T(p) vs. Worker Count")
    ax_speedup.set_xlabel("Workers (p)")
    ax_speedup.set_ylabel("Speedup S(p)")
    ax_speedup.set_xticks(list(worker_counts))
    ax_speedup.grid(True, linestyle="--", alpha=0.4)
    ax_speedup.legend()

    fig.suptitle(
        f"CSC-440 Parallel Web Crawler Benchmark | "
        f"Python {system_info['python_version']} | {system_info['os']} | "
        f"{system_info['cpu']} | {system_info['ram_gb']} GiB RAM",
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_plot)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CSC-440 web crawler benchmarks.")
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--latency", type=float, default=DEFAULT_SERVER_LATENCY)
    parser.add_argument("--hosts", type=int, default=DEFAULT_HOST_COUNT)
    args = parser.parse_args()

    system_info = collect_system_info()
    print("=== System Environment ===")
    for key, val in system_info.items():
        print(f"  {key}: {val}")
    print("\n=== Running Benchmarks ===")

    run_benchmarks(
        repetitions=args.repetitions,
        server_latency=args.latency,
        host_count=args.hosts,
    )
    print("\nSaved benchmark_results.csv, benchmark_system_info.json, and benchmark_plot.png.")


if __name__ == "__main__":
    main()
