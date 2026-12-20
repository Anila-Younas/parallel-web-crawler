"""OpenMP, MPI and CUDA parts against serial references. Skipped if a tool is missing."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

from analytics.corpus import Corpus, generate_corpus, tokenize
from experiments.lab_bench import bench_crawl, run_mpi
from experiments.synthetic_site import get_preset
from hpc import mpirun
from hpc.gpu import blocks_for, reference
from hpc.mpirun import find_mpiexec, mpi_python
from hpc.native import Toolchain, export_corpus, run_command

CORPUS = generate_corpus(300)


@pytest.fixture(scope="module")
def omp(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("omp")
    try:
        tc = Toolchain()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    return tc, tc.build(tmp), export_corpus(CORPUS, tmp / "corpus.bin")


@pytest.fixture(scope="module")
def mpi():
    try:
        find_mpiexec(mpi_python())
    except RuntimeError as exc:
        pytest.skip(str(exc))


# -- OpenMP -----------------------------------------------------------------


@pytest.mark.parametrize("threads", [1, 3, 8])
@pytest.mark.parametrize("cmd", ["selftest", "stats", "schedule", "index", "pipeline", "diff", "budget"])
def test_openmp_equals_serial(omp, cmd, threads):
    rows = run_command(*omp, cmd, threads, 1, 24)
    assert rows and all(r["ok"] for r in rows), rows


def test_openmp_stats_equal_python(omp):
    words = [len(tokenize(t)) for t in CORPUS.texts]
    term = tokenize(CORPUS.texts[0])[0]
    hits = [tokenize(t).count(term) for t in CORPUS.texts]
    pages = [i for i, h in enumerate(hits) if h]
    row = run_command(*omp, "stats", 4, 1)[1]
    assert (row["words"], row["sumsq"], row["min"], row["max"]) == (sum(words), sum(w * w for w in words), min(words), max(words))
    assert (row["hits"], row["first"], row["last"]) == (sum(hits), pages[0], pages[-1])


def test_openmp_index_has_every_posting(omp):
    counts = Counter(w for t in CORPUS.texts for w in tokenize(t))
    for row in run_command(*omp, "index", 4, 1):
        assert (row["postings"], row["terms"]) == (sum(counts.values()), len(counts))


def test_openmp_partition_covers_pages_once(omp):
    rows = run_command(*omp, "team", 7, 1)
    ranges = sorted((r["lo"], r["hi"]) for r in rows if "lo" in r)
    assert len(ranges) == 7 and ranges[0][0] == 0 and ranges[-1][1] == CORPUS.n
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))


def test_openmp_protected_counters_are_exact(omp):
    rows = {r["variant"]: r for r in run_command(*omp, "sync", 8, 2)}
    for name in ("critical", "atomic", "lock", "reduction"):
        assert rows[name]["ok"] and rows[name]["lowest"] == rows[name]["expected"]
    # The race is allowed to be right by luck; it can never count too many.
    assert rows["race-INCORRECT"]["lowest"] <= rows["race-INCORRECT"]["expected"]


def test_openmp_tiny_corpus_and_bad_arguments(omp, tmp_path):
    tc, exe, _ = omp
    one = export_corpus(Corpus(["https://a.example/"], ["Hello, hello WORLD"]), tmp_path / "one.bin")
    for cmd in ("team", "stats", "index", "pipeline", "budget", "diff"):
        assert all(r.get("ok", True) for r in run_command(tc, exe, one, cmd, 4, 1))
    with pytest.raises(RuntimeError):
        run_command(tc, exe, one, "nonsense", 4, 1)


# -- MPI --------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 3, 4])
def test_mpi_pagerank_and_plan_equal_serial(mpi, n):
    (row,) = run_mpi(n, "hpc.mpi_pagerank", ["--nodes", "3001", "--reps", "1"])
    assert row["ok"] and row["processes"] == n
    rows = run_mpi(n, "hpc.mpi_plan", ["--pages", "4099", "--reps", "1"])
    assert len(rows) == 6 and all(r["ok"] for r in rows)


def test_mpi_crawl_equals_serial_crawl(mpi):
    configs = [(1, []), (3, []), (3, ["--exchange", "sendrecv"]), (2, ["--threads", "3"]), (3, ["--mode", "master"])]
    rows = bench_crawl(get_preset("tiny"), configs, 1)
    assert len(rows) == 5 and all(r["ok"] for r in rows), rows
    assert all(sum(r["pages_per_rank"]) == r["rows"] for r in rows)
    assert rows[-1]["pages_per_rank"][0] == 0  # the master only coordinates


def test_mpi_safe_orders_finish_and_unsafe_order_deadlocks(mpi):
    for order in ("evenodd", "sendrecv"):
        r = mpirun.run(4, "hpc.mpi_deadlock", ["--order", order, "--synchronous", "--size", "100000"], capture=True, timeout=60)
        assert r.returncode == 0 and "PASS" in r.stdout
    r = mpirun.run(4, "hpc.mpi_deadlock", ["--order", "unsafe", "--synchronous", "--size", "1", "--limit", "2"], capture=True, timeout=60)
    assert r.returncode != 0 and "PASS" not in r.stdout


# -- CUDA -------------------------------------------------------------------


def test_gpu_helpers():
    assert [blocks_for(1000, t) for t in (128, 256, 1024)] == [8, 4, 1]
    assert np.allclose(reference(np.zeros(2, np.float32), np.ones(2, np.float32)), 3.0)


def test_gpu_kernels_in_simulator():
    """Correctness only. Uses this Python, or the WSL lab environment on Windows."""
    args = ["-m", "hpc.gpu", "--simulate", "--pages", "203", "--threads", "64"]
    commands = [[sys.executable, *args]]
    if sys.platform == "win32":
        commands.append(["wsl", "--", "bash", "-c", "~/.venvs/pdc-labs/bin/python " + " ".join(args)])
    for cmd in commands:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=180, cwd=mpirun.REPO, env=os.environ)
        except FileNotFoundError:
            continue
        lines = [s for s in r.stdout.splitlines() if s.startswith("{")]
        if lines:
            row = json.loads(lines[-1])
            assert r.returncode == 0 and row["ok"] and row["index_ok"] and row["add_ok"]
            assert row["blocks"] == 4 and row["idle_threads"] == 53
            return
    pytest.skip("numba-cuda is not installed")
