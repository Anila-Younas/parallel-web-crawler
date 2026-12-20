"""Environment evidence recorded next to every benchmark result (system_info.json)."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import sysconfig
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

PACKAGES: tuple[str, ...] = (
    "requests",
    "urllib3",
    "beautifulsoup4",
    "lxml",
    "numpy",
    "scipy",
    "matplotlib",
    "psutil",
    "pytest",
    "fastapi",
    "uvicorn",
    "playwright",
    "mpi4py",
)
REPO_ROOT = Path(__file__).resolve().parent.parent


def gil_enabled() -> bool:
    """True when the GIL is active (always True before CPython 3.13)."""
    probe = getattr(sys, "_is_gil_enabled", None)
    return bool(probe()) if probe is not None else True


def free_threaded_build() -> bool:
    """True for a free-threaded (``python3.14t``) interpreter build."""
    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _run_quiet(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=str(REPO_ROOT)
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _power_info() -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        battery = psutil.sensors_battery()
    except (AttributeError, NotImplementedError, OSError):
        battery = None
    if battery is not None:
        info["battery_percent"] = battery.percent
        info["power_plugged"] = battery.power_plugged
    if sys.platform == "win32":
        info["power_scheme"] = _run_quiet(["powercfg", "/getactivescheme"])
    return info


def collect_system_info(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a JSON-serializable snapshot of hardware, OS, interpreter and packages."""
    try:
        freq = psutil.cpu_freq()
        freq_info = (
            {"current_mhz": round(freq.current, 1), "max_mhz": round(freq.max, 1)}
            if freq
            else None
        )
    except (NotImplementedError, OSError):
        freq_info = None
    vm = psutil.virtual_memory()
    from crawler.common import BS4_PARSER

    info: dict[str, Any] = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "cpu": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "os_cpu_count": os.cpu_count(),
        "cpu_freq": freq_info,
        "ram_total_gb": round(vm.total / 1024**3, 2),
        "ram_available_gb_at_start": round(vm.available / 1024**3, 2),
        "os": platform.platform(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "python_version": platform.python_version(),
        "python_full_version": sys.version,
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "python_build": list(platform.python_build()),
        "free_threaded_build": free_threaded_build(),
        "gil_enabled": gil_enabled(),
        "bs4_parser": BS4_PARSER,
        "packages": _package_versions(),
        "power": _power_info(),
        "git_commit": _run_quiet(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(_run_quiet(["git", "status", "--porcelain"])),
    }
    if extra:
        info.update(extra)
    return info


def write_system_info(path: str | Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    info = collect_system_info(extra)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    print(json.dumps(collect_system_info(), indent=2))
