"""GIL experiment: where should CPU-bound parsing run on a parse-heavy crawl?

Compared configurations (each against its OWN serial baseline, same interpreter
and same HTML backend, because the backend changes both speed and output):

    interpreter  x  HTML backend        x  variant                     x  p
    py -3.14        lxml / html.parser     seq | threads (inline parse)   1,2,4,8,...
    py -3.14t       auto (see below)       hybrid-thread | hybrid-process

* threads / hybrid-thread on the GIL build: parsing is serialized by the GIL.
* the same on the free-threaded build with the GIL disabled: parse threads
  can run in parallel (if the extension modules keep the GIL off).
* hybrid-process: one GIL per worker process on either build; pays IPC.

Backend confound: a free-threaded run uses html.parser unless the installed
lxml keeps the GIL disabled (crawler/parser_backend.py). The GIL build is
therefore also measured with ``CRAWLER_HTML_PARSER=html.parser`` so
"GIL vs no GIL" can be compared at equal backend.

The site server runs in a separate process under the parent interpreter; each
(interpreter, backend) combination runs in its own child process which does
the timing and verification and appends rows to ``raw_runs.csv``.

Usage::

    py -3.14 -m experiments.gil_comparison --out results/gil
    py -3.14 -m experiments.gil_comparison --python "py -3.14" --python "py -V:3.14t" --out results/gil
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VARIANTS = ("seq", "threads", "hybrid-thread", "hybrid-process")
DEFAULT_WORKERS = (1, 2, 4, 8, 12)


def parse_heavy_spec(n_pages: int = 100, seed: int = 440) -> Any:
    """Large pages, tiny latency, no bandwidth cap: parse CPU dominates T_serial."""
    from experiments.synthetic_site import SiteSpec, SizeClass

    return SiteSpec(
        n_pages=n_pages,
        seed=seed,
        n_hosts=8,
        size_mix=(
            SizeClass("medium", 0.6, 180_000, 220_000),
            SizeClass("large", 0.4, 800_000, 1_200_000),
        ),
        latency_ms=5.0,
        latency_jitter_ms=1.0,
        bandwidth_bytes_per_s=0.0,
        dynamic_fraction=0.0,
        duplicate_fraction=0.0,
        near_duplicate_fraction=0.0,
        slow_fraction=0.0,
        error_fraction=0.0,
        dead_link_fraction=0.0,
    )


# ---------------------------------------------------------------------------
# Child: runs inside the interpreter under test
# ---------------------------------------------------------------------------


def _child(args: argparse.Namespace) -> int:
    # parser_backend reads CRAWLER_HTML_PARSER (set by the parent) before bs4.
    from crawler.common import BS4_PARSER, UrlEntry, WorkerOversubscriptionWarning
    from crawler.parallel import crawl_entries_parallel
    from crawler.parser_backend import decision_reason, free_threaded_build, gil_enabled
    from crawler.sequential import crawl_entries_sequential
    from experiments.compare import EXACT, results_digest

    seeds = json.loads(args.seeds_json)
    kw = json.loads(args.kwargs_json)
    entries = [UrlEntry(id=i + 1, url=u) for i, u in enumerate(seeds)]
    label = args.label

    def run(variant: str, p: int, stats: dict[str, Any]) -> list[Any]:
        if variant == "seq":
            stats["parse_mode"] = "inline"
            return crawl_entries_sequential(entries, **kw)
        mode = {"threads": "inline", "hybrid-thread": "thread", "hybrid-process": "process"}[variant]
        return crawl_entries_parallel(
            entries,
            max_workers=p,
            parse_mode=mode,
            parse_workers=p,
            run_stats=stats,
            **kw,
        )

    import gc
    import random

    reference = run("seq", 1, {})  # untimed warm-up + reference
    ref_digest = results_digest(reference, level=EXACT)
    configs = [("seq", 1)] + [(v, p) for v in args.variants if v != "seq" for p in args.workers]
    rows: list[dict[str, Any]] = []
    for rep in range(1, args.reps + 1):
        order = list(configs)
        random.Random(f"gil:{label}:{rep}").shuffle(order)
        for idx, (variant, p) in enumerate(order, start=1):
            stats: dict[str, Any] = {}
            gc.collect()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", WorkerOversubscriptionWarning)
                t0 = time.perf_counter()
                res = run(variant, p, stats)
                wall = time.perf_counter() - t0
            verified = "PASS-exact" if results_digest(res, level=EXACT) == ref_digest else "FAIL"
            row = {
                "run_uid": uuid.uuid4().hex[:12],
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "suite": "gil",
                "size": label,
                "variant": variant,
                "workers": p,
                "rep": rep,
                "order_in_rep": idx,
                "wall_s": round(wall, 6),
                "rows": len(res),
                "sum_fetch_s": round(sum(r.fetch_ms for r in res) / 1000.0, 6),
                "sum_parse_s": round(sum(r.parse_ms for r in res) / 1000.0, 6),
                "pool_startup_s": round(stats.get("pool_startup_ms", 0.0) / 1000.0, 6),
                "sum_queue_wait_s": round(stats.get("sum_queue_wait_ms", 0.0) / 1000.0, 6),
                "sum_ipc_s": round(stats.get("sum_ipc_ms", 0.0) / 1000.0, 6),
                "verified": verified,
                "gil_enabled": gil_enabled(),
                "free_threaded_build": free_threaded_build(),
                "bs4_parser": BS4_PARSER,
                "parser_reason": decision_reason(),
                "python_version": sys.version.split()[0],
                "python_executable": sys.executable,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            del res
    return 0


# ---------------------------------------------------------------------------
# Parent: orchestrates interpreters, writes CSVs, summary and plots
# ---------------------------------------------------------------------------

RAW_FIELDS = (
    "run_uid",
    "started_at_utc",
    "suite",
    "size",
    "variant",
    "workers",
    "rep",
    "order_in_rep",
    "wall_s",
    "rows",
    "sum_fetch_s",
    "sum_parse_s",
    "pool_startup_s",
    "sum_queue_wait_s",
    "sum_ipc_s",
    "verified",
    "gil_enabled",
    "free_threaded_build",
    "bs4_parser",
    "parser_reason",
    "python_version",
    "python_executable",
)


def _probe(python_cmd: list[str]) -> dict[str, Any] | None:
    code = (
        "import json, sys, sysconfig; print(json.dumps({'version': sys.version.split()[0], "
        "'free_threaded': bool(sysconfig.get_config_var('Py_GIL_DISABLED')), "
        "'gil': getattr(sys, '_is_gil_enabled', lambda: True)(), 'exe': sys.executable}))"
    )
    try:
        out = subprocess.run(python_cmd + ["-c", code], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    try:
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return None


def _combos(pythons: Sequence[str], parsers: Sequence[str]) -> list[tuple[str, list[str], str | None, dict[str, Any]]]:
    combos = []
    for py in pythons:
        cmd = [py] if os.path.isfile(py) else [t.strip('"') for t in shlex.split(py, posix=False)]
        info = _probe(cmd)
        if info is None:
            print(f"[gil] interpreter {py!r} not available - skipped", file=sys.stderr)
            continue
        tag = f"py{info['version']}{'t' if info['free_threaded'] else ''}"
        if info["free_threaded"]:
            combos.append((f"{tag}-auto", cmd, None, info))
        else:
            for parser in parsers:
                combos.append((f"{tag}-gil-{parser}", cmd, parser, info))
    return combos


def run_comparison(
    *,
    pythons: Sequence[str],
    parsers: Sequence[str],
    variants: Sequence[str],
    workers: Sequence[int],
    reps: int,
    n_pages: int,
    out_dir: Path,
    overwrite: bool = False,
) -> Path:
    import csv

    from experiments.run_matrix import summarize, write_summary
    from experiments.synthetic_site import SyntheticSiteProcess, crawl_kwargs_for
    from experiments.sysinfo import write_system_info

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_runs.csv"
    if raw_path.exists() and not overwrite:
        raise FileExistsError(f"{raw_path} exists; pass --overwrite (old file kept as *.bak)")
    if raw_path.exists():
        raw_path.rename(raw_path.with_suffix(f".{int(time.time())}.bak"))

    spec = parse_heavy_spec(n_pages)
    combos = _combos(pythons, parsers)
    if not combos:
        raise RuntimeError("no usable interpreter")
    write_system_info(
        out_dir / "system_info.json",
        extra={
            "experiment": "gil_comparison",
            "spec": spec.to_dict(),
            "interpreters": {label: info for label, _cmd, _p, info in combos},
        },
    )
    with raw_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDS)
        writer.writeheader()
        with SyntheticSiteProcess(spec) as site:
            kw = crawl_kwargs_for(spec)
            for label, cmd, parser, _info in combos:
                env = dict(os.environ)
                env.pop("CRAWLER_HTML_PARSER", None)
                if parser is not None:
                    env["CRAWLER_HTML_PARSER"] = parser
                child = cmd + [
                    "-m",
                    "experiments.gil_comparison",
                    "--child",
                    "--label",
                    label,
                    "--seeds-json",
                    json.dumps(site.seed_urls()),
                    "--kwargs-json",
                    json.dumps(kw),
                    "--reps",
                    str(reps),
                    "--variants",
                    *variants,
                    "--workers",
                    *map(str, workers),
                ]
                print(f"[gil] {label}: {' '.join(cmd)}", flush=True)
                proc = subprocess.Popen(child, stdout=subprocess.PIPE, text=True, cwd=str(REPO_ROOT), env=env)
                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    row = json.loads(line)
                    writer.writerow({k: row.get(k, "") for k in RAW_FIELDS})
                    handle.flush()
                    print(
                        f"[gil] {label:<24} rep {row['rep']} {row['variant']:<15} p={row['workers']:<2} "
                        f"{row['wall_s']:8.3f}s {row['verified']}",
                        flush=True,
                    )
                if proc.wait() != 0:
                    print(f"[gil] child for {label} exited with {proc.returncode}", file=sys.stderr)

    with raw_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    write_summary(out_dir / "summary.csv", summarize(rows))
    return out_dir / "summary.csv"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GIL vs free-threaded vs process parse pool.")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--label", default="", help=argparse.SUPPRESS)
    parser.add_argument("--seeds-json", default="[]", help=argparse.SUPPRESS)
    parser.add_argument("--kwargs-json", default="{}", help=argparse.SUPPRESS)
    parser.add_argument(
        "--python",
        action="append",
        dest="pythons",
        default=None,
        help='Interpreter command, repeatable (default: this interpreter). e.g. --python "py -V:3.14t"',
    )
    parser.add_argument("--parsers", nargs="+", default=["lxml", "html.parser"], help="Backends for GIL interpreters.")
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    parser.add_argument("--workers", nargs="+", type=int, default=list(DEFAULT_WORKERS))
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--pages", type=int, default=100)
    parser.add_argument("--out", default="results/gil")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    if args.child:
        return _child(args)
    pythons = args.pythons or [sys.executable]
    out_dir = Path(args.out)
    try:
        summary = run_comparison(
            pythons=pythons,
            parsers=args.parsers,
            variants=args.variants,
            workers=sorted(set(args.workers)),
            reps=args.reps,
            n_pages=args.pages,
            out_dir=out_dir,
            overwrite=args.overwrite,
        )
    except (FileExistsError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not args.no_plots:
        from experiments.plots import make_plots

        for path in make_plots(summary, out_dir / "plots"):
            print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
