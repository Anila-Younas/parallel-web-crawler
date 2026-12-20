"""Build and run the OpenMP corpus tools (hpc/native/corpus_omp.c).

    py -3.14 -m hpc.native --cmd all --docs 2000 --threads 1 2 4 8
    py -3.14 -m hpc.native --cmd schedule --db corpus.db --threads 8

Uses gcc from PATH, or gcc inside WSL on Windows (the Lab 1 setup). Prints one
JSON object per measurement; --out also writes them to a CSV file.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

import numpy as np

from analytics import minhash, pagerank
from analytics.corpus import Corpus, generate_corpus

SOURCE = Path(__file__).resolve().parent / "native" / "corpus_omp.c"
COMMANDS = ("selftest", "team", "stats", "schedule", "sync", "index", "pipeline", "diff", "budget")
MAGIC = 0x4350524F5553


def export_corpus(corpus: Corpus, path: str | Path, max_pairs: int = 24) -> Path:
    """Write texts, PageRank, sizes, hosts and near-duplicate pairs for the C program."""
    blobs = [t.lower().encode("utf-8") for t in corpus.texts]
    offsets = np.zeros(corpus.n + 1, dtype=np.int64)
    np.cumsum([len(b) for b in blobs], out=offsets[1:])
    graph = pagerank.Graph.from_edges(corpus.n, corpus.src, corpus.dst)
    ranks = pagerank.pagerank_serial(graph).ranks
    hosts: dict[str, int] = {}
    host_ids = [hosts.setdefault(urlsplit(u).netloc, len(hosts)) for u in corpus.urls]
    clusters = [sorted(c) for c in minhash.dedup_serial(corpus.texts, corpus.n).clusters]
    pairs = [(c[0], other) for c in clusters for other in c[1:]]
    pairs = sorted(pairs, key=lambda ab: (-len(blobs[ab[0]]), ab))[:max_pairs]
    path = Path(path)
    with path.open("wb") as f:
        f.write(struct.pack("<3q", MAGIC, corpus.n, len(pairs)))
        f.write(offsets.tobytes())
        f.write(np.asarray(ranks, dtype=np.float64).tobytes())
        f.write(np.diff(offsets).tobytes())
        f.write(np.asarray(host_ids, dtype=np.int64).tobytes())
        f.write(np.asarray(pairs, dtype=np.int64).tobytes())
        f.write(b"".join(blobs))
    return path


class Toolchain:
    """Runs gcc and the compiled program natively, or through WSL on Windows."""

    def __init__(self) -> None:
        self.wsl = False
        if shutil.which("gcc"):
            return
        if sys.platform == "win32" and shutil.which("wsl"):
            probe = subprocess.run(["wsl", "--", "gcc", "--version"], capture_output=True)
            if probe.returncode == 0:
                self.wsl = True
                return
        raise RuntimeError("gcc not found (install gcc, or WSL with build-essential as in Lab 1)")

    def path(self, p: str | Path) -> str:
        p = Path(p).resolve()
        return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}" if self.wsl else str(p)

    def run(self, args: list[str], timeout: float = 600) -> str:
        # --exec bypasses the Linux shell, so spaces in paths survive.
        cmd = (["wsl", "--exec"] if self.wsl else []) + args
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=timeout)
        if r.returncode:
            raise RuntimeError(f"{args[0]} failed ({r.returncode}): {r.stderr.strip()}")
        return r.stdout

    def build(self, out_dir: str | Path) -> str:
        name = "corpus_omp.exe" if sys.platform == "win32" and not self.wsl else "corpus_omp"
        exe = self.path(Path(out_dir) / name)
        self.run(["gcc", "-O2", "-Wall", "-fopenmp", self.path(SOURCE), "-o", exe])
        return exe


def run_command(
    tc: Toolchain, exe: str, corpus_file: Path, cmd: str, threads: int, reps: int = 3, candidates: int = 40
) -> list[dict[str, Any]]:
    out = tc.run([exe, cmd, tc.path(corpus_file), str(threads), str(reps), str(candidates)])
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def with_speedup(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("time_s"):
        row["speedup"] = round(row["serial_s"] / row["time_s"], 4)
        row["efficiency"] = round(row["speedup"] / row["threads"], 4)
    return row


def write_csv(rows: Sequence[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OpenMP corpus tools.")
    ap.add_argument("--cmd", choices=("all", *COMMANDS), default="all")
    ap.add_argument("--db", help="corpus.db (default: generate a corpus)")
    ap.add_argument("--docs", type=int, default=2000)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--candidates", type=int, default=40, help="pages considered by budget (max 64)")
    ap.add_argument("--out", help="CSV file")
    args = ap.parse_args(argv)
    corpus = Corpus.load_db(args.db) if args.db else generate_corpus(args.docs)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tc = Toolchain()
        exe = tc.build(tmp)
        data = export_corpus(corpus, Path(tmp) / "corpus.bin")
        for cmd in COMMANDS if args.cmd == "all" else (args.cmd,):
            for p in args.threads:
                for row in run_command(tc, exe, data, cmd, p, args.reps, args.candidates):
                    rows.append(with_speedup(row))
                    print(json.dumps(row), flush=True)
    if args.out:
        write_csv(rows, args.out)
    return int(any(r.get("ok") is False and "INCORRECT" not in r["variant"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
