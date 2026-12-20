"""Launch an hpc MPI module: python -m hpc.mpirun -n 4 hpc.mpi_pagerank --nodes 200000

Looks for mpiexec next to this Python (pip package impi-rt) and then on PATH.
Set MPI_PYTHON to use another interpreter, e.g. a virtual environment that has
mpi4py: $env:MPI_PYTHON = "$HOME\\.venvs\\pdc-labs\\Scripts\\python.exe"
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parent.parent
DEFAULT_VENV = Path.home() / ".venvs" / "pdc-labs"


def mpi_python() -> str:
    """Interpreter that has mpi4py: $MPI_PYTHON, then this one, then the lab venv."""
    if os.environ.get("MPI_PYTHON"):
        return os.environ["MPI_PYTHON"]
    import importlib.util

    if importlib.util.find_spec("mpi4py"):
        return sys.executable
    for candidate in (DEFAULT_VENV / "Scripts" / "python.exe", DEFAULT_VENV / "bin" / "python"):
        if candidate.exists():
            return str(candidate)
    raise RuntimeError("mpi4py not found: pip install -r requirements-labs.txt (see README)")


def find_mpiexec(python: str) -> str:
    prefix = Path(python).parent.parent
    for candidate in (prefix / "Library" / "bin" / "mpiexec.exe", prefix / "bin" / "mpiexec"):
        if candidate.exists():
            return str(candidate)
    found = shutil.which("mpiexec")
    if not found:
        raise RuntimeError("mpiexec not found: pip install -r requirements-labs.txt (see README)")
    return found


def run(n: int, module: str, args: Sequence[str] = (), *, capture: bool = False, timeout: float | None = None):
    python = mpi_python()
    cmd = [find_mpiexec(python), "-n", str(n), python, "-X", "utf8", "-m", module, *args]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return subprocess.run(
        cmd, cwd=REPO, env=env, timeout=timeout, capture_output=capture, text=True, encoding="utf-8", stdin=subprocess.DEVNULL
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run an hpc MPI module.")
    ap.add_argument("-n", type=int, default=4, help="number of processes")
    ap.add_argument("module")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    return run(a.n, a.module, a.args).returncode


if __name__ == "__main__":
    raise SystemExit(main())
