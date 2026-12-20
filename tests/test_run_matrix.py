"""Offline tests for the A3 benchmark matrix, its statistics, and the plots."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from experiments.plots import make_plots
from experiments.run_matrix import (
    RAW_FIELDS,
    SUMMARY_FIELDS,
    amdahl_speedup,
    fit_amdahl_f,
    karp_flatt,
    main as matrix_main,
    summarize,
)


def test_karp_flatt_and_amdahl_formulas() -> None:
    assert karp_flatt(2.0, 1) is None
    assert karp_flatt(4.0, 4) == pytest.approx(0.0)
    # Amdahl with f=0.2 at p=4: S = 1/(0.2+0.2) = 2.5 -> e must recover 0.2.
    s = amdahl_speedup(0.2, 4)
    assert s == pytest.approx(2.5)
    assert karp_flatt(s, 4) == pytest.approx(0.2)
    assert amdahl_speedup(0.0, 8) == pytest.approx(8.0)


def test_fit_amdahl_recovers_known_serial_fraction() -> None:
    f_true = 0.15
    pts = [(p, 1.0 / amdahl_speedup(f_true, p)) for p in (1, 2, 4, 8, 10, 12)]
    assert fit_amdahl_f(pts) == pytest.approx(f_true, abs=1e-12)
    assert fit_amdahl_f([(1, 1.0)]) is None
    # Super-linear data clamps to 0, not negative.
    assert fit_amdahl_f([(2, 0.4), (4, 0.2)]) == 0.0


def _row(size: str, variant: str, p: int, rep: int, wall: float, verified: str = "PASS-exact") -> dict[str, object]:
    return {
        "suite": "crawl",
        "size": size,
        "variant": variant,
        "workers": p,
        "rep": rep,
        "wall_s": wall,
        "verified": verified,
    }


def test_summarize_math_on_fixed_inputs() -> None:
    rows = [
        _row("small", "seq", 1, 1, 10.0),
        _row("small", "seq", 1, 2, 12.0),
        _row("small", "threads", 2, 1, 6.0),
        _row("small", "threads", 2, 2, 6.0),
        _row("small", "threads", 4, 1, 4.0),
        _row("small", "threads", 4, 2, 4.0, verified="FAIL"),
    ]
    out = {(r["variant"], r["workers"]): r for r in summarize(rows)}
    seq = out[("seq", 1)]
    assert seq["mean_s"] == pytest.approx(11.0)
    assert seq["std_s"] == pytest.approx(math.sqrt(2.0))
    t2 = out[("threads", 2)]
    assert t2["speedup"] == pytest.approx(11.0 / 6.0)
    assert t2["efficiency"] == pytest.approx(11.0 / 12.0)
    assert t2["karp_flatt"] == pytest.approx((6.0 / 11.0 - 0.5) / 0.5)
    t4 = out[("threads", 4)]
    assert t4["speedup"] == pytest.approx(2.75)
    assert t4["verified_all"] is False
    assert t2["verified_all"] is True
    f = t2["amdahl_f"]
    assert f == t4["amdahl_f"]
    assert t4["amdahl_speedup"] == pytest.approx(1.0 / (f + (1 - f) / 4))


def test_summarize_single_rep_has_blank_std() -> None:
    out = summarize([_row("small", "seq", 1, 1, 5.0), _row("small", "threads", 2, 1, 3.0)])
    assert all(r["std_s"] is None for r in out)
    assert out[1]["speedup_std"] is None


def test_matrix_end_to_end_tiny(tmp_path: Path) -> None:
    out = tmp_path / "res"
    argv = ["--sizes", "tiny", "--reps", "2", "--workers", "1", "2", "--out", str(out)]
    assert matrix_main(argv) == 0

    with (out / "raw_runs.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == RAW_FIELDS
        raw = list(reader)
    # seq x2 + (threads, threads-streaming, hybrid-process) x (p=1,2) x 2 reps
    assert len(raw) == 2 + 3 * 2 * 2
    assert all(r["verified"].startswith("PASS") for r in raw), [r["verified"] for r in raw]
    assert {r["gil_enabled"] for r in raw} <= {"True", "False"}
    orders = [[int(r["order_in_rep"]) for r in raw if r["rep"] == rep] for rep in ("1", "2")]
    assert all(sorted(o) == list(range(1, 8)) for o in orders)
    hybrid = [r for r in raw if r["variant"] == "hybrid-process"]
    assert all(r["parse_mode"] == "process" and float(r["pool_startup_s"]) > 0 for r in hybrid)
    assert all(r["parse_mode"] == "inline" for r in raw if r["variant"] != "hybrid-process")

    with (out / "summary.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == SUMMARY_FIELDS
        summary = list(reader)
    assert len(summary) == 7
    info = json.loads((out / "system_info.json").read_text(encoding="utf-8"))
    for key in ("cpu", "physical_cores", "logical_cores", "ram_total_gb", "python_version", "gil_enabled", "packages", "timed_region"):
        assert key in info
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["presets"]["tiny"]["n_pages"] == 40

    # Existing measurements are never overwritten silently.
    assert matrix_main(argv) == 2
    # --resume finds every run already done and only re-summarizes.
    assert matrix_main(argv + ["--resume"]) == 0
    with (out / "raw_runs.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == len(raw)

    pngs = make_plots(out / "summary.csv", out / "plots")
    names = {p.name for p in pngs}
    for metric in ("time", "speedup", "efficiency", "karpflatt"):
        assert f"crawl_threads_{metric}.png" in names
    assert "crawl_hybrid-process_speedup.png" in names
    assert "crawl_variants_speedup_tiny.png" in names
    assert all(p.stat().st_size > 10_000 for p in pngs)


def test_raw_writer_upgrades_old_header_losslessly(tmp_path: Path) -> None:
    from experiments.run_matrix import RawRunWriter

    path = tmp_path / "raw_runs.csv"
    old_fields = RAW_FIELDS[:21]  # header written by the Phase 1 harness
    with path.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=old_fields)
        w.writeheader()
        w.writerow({k: f"v-{k}" for k in old_fields})
    writer = RawRunWriter(path)
    writer.write({k: "new" for k in RAW_FIELDS})
    writer.close()
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == RAW_FIELDS
        rows = list(reader)
    assert [rows[0][k] for k in old_fields] == [f"v-{k}" for k in old_fields]
    assert rows[0]["parse_mode"] == "" and rows[1]["parse_mode"] == "new"


def test_matrix_requires_seq_baseline(tmp_path: Path) -> None:
    assert matrix_main(["--sizes", "tiny", "--variants", "threads", "--out", str(tmp_path)]) == 2


def test_warm_variant_starts_pool_outside_timed_region(tmp_path: Path) -> None:
    out = tmp_path / "warm"
    argv = ["--sizes", "tiny", "--reps", "1", "--workers", "2", "--out", str(out),
            "--variants", "seq", "hybrid-process", "hybrid-process-warm"]
    assert matrix_main(argv) == 0
    with (out / "raw_runs.csv").open(encoding="utf-8", newline="") as handle:
        raw = {r["variant"]: r for r in csv.DictReader(handle)}
    cold, warm = raw["hybrid-process"], raw["hybrid-process-warm"]
    assert cold["verified"] == warm["verified"] == "PASS-exact"
    # cold: start-up inside wall_s; warm: measured separately, before the timer
    assert float(cold["pool_startup_s"]) > 0 and float(cold["pool_prestart_s"]) == 0
    assert float(warm["pool_startup_s"]) == 0 and float(warm["pool_prestart_s"]) > 0
    assert warm["parse_mode"] == "process"
