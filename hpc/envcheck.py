"""Which parallel tools does this machine have? (Lab 1 checklist)

    py -3.14 -m hpc.envcheck
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys

from hpc import mpirun
from hpc.native import Toolchain


def openmp() -> str:
    tc = Toolchain()
    version = tc.run(["gcc", "--version"]).splitlines()[0]
    return f"available: {version}" + (" (inside WSL)" if tc.wsl else "")


def mpi() -> str:
    r = mpirun.run(2, "hpc.envcheck", ["--mpi-hello"], capture=True, timeout=60)
    lines = sorted(r.stdout.split("\n"))
    if r.returncode or not any("rank 1 of 2" in s for s in lines):
        raise RuntimeError(r.stderr.strip() or "mpiexec failed")
    return "available: " + next(s for s in lines if "rank 0" in s)


def cuda() -> str:
    if not shutil.which("nvidia-smi"):
        return "not available: no NVIDIA driver (hpc.gpu still runs with --simulate)"
    return "available: " + subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()


def opencl() -> str:
    code = (
        "import pyopencl as cl\n"
        "print('; '.join(f'{d.name.strip()} ({cl.device_type.to_string(d.type)}, {d.max_compute_units} units)'"
        " for p in cl.get_platforms() for d in p.get_devices()))"
    )
    r = subprocess.run([mpirun.mpi_python(), "-c", code], capture_output=True, text=True, timeout=60)
    if r.returncode:
        return "not available: " + r.stderr.strip().splitlines()[-1]
    return "available: " + r.stdout.strip()


def main() -> int:
    if "--mpi-hello" in sys.argv:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        print(f"rank {comm.rank} of {comm.size} on {MPI.Get_processor_name()}, {MPI.Get_library_version().splitlines()[0]}", flush=True)
        return 0
    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(f"python   {platform.python_version()}, GIL {'on' if gil else 'off'}, {os.cpu_count()} logical CPUs")
    for name, probe in (("openmp", openmp), ("mpi", mpi), ("cuda", cuda), ("opencl", opencl)):
        try:
            print(f"{name:<8} {probe()}")
        except Exception as exc:  # noqa: BLE001 - a checklist reports every failure
            print(f"{name:<8} not available: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
