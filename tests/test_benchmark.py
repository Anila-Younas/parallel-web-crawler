"""Offline tests for benchmark.py CLI parsing, size skipping, and output routing."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from benchmark import (
    build_arg_parser,
    default_output_paths,
    main as benchmark_main,
    run_benchmarks,
    validate_worker_counts,
)
from tests.conftest import LocalServerHandle


def test_benchmark_arg_parser_and_worker_limit() -> None:
    parser = build_arg_parser()

    default_args = parser.parse_args([])
    assert default_args.mode == "local"
    assert default_args.scenario == "uniform"
    assert default_args.urls_file == "sample_urls.txt"
    assert default_args.sizes == [10, 30, 60, 100]
    assert default_args.workers == [1, 2, 4, 8]
    assert default_args.reps == 5
    assert default_args.timeout is None

    live_args = parser.parse_args(
        [
            "--mode",
            "live",
            "--urls-file",
            "custom.txt",
            "--sizes",
            "10",
            "30",
            "--workers",
            "1",
            "4",
            "--reps",
            "2",
            "--timeout",
            "7.5",
        ]
    )
    assert live_args.mode == "live"
    assert live_args.urls_file == "custom.txt"
    assert live_args.sizes == [10, 30]
    assert live_args.workers == [1, 4]
    assert live_args.reps == 2
    assert live_args.timeout == 7.5

    # The former hard cap of 8 is gone: 10 and 12 (the A3 matrix) are valid.
    assert validate_worker_counts([1, 2, 4, 8, 10, 12]) == [1, 2, 4, 8, 10, 12]
    with pytest.raises(ValueError, match="between 1 and 64"):
        validate_worker_counts([1, 2, 65])
    with pytest.raises(ValueError, match="between 1 and 64"):
        validate_worker_counts([0])

    with pytest.raises(SystemExit):
        benchmark_main(["--workers", "1", "65"])


def test_default_output_paths_are_distinct_for_local_and_live() -> None:
    local_paths = default_output_paths("local")
    live_paths = default_output_paths("live")
    uneven_paths = default_output_paths("local", "uneven")
    assert local_paths == (
        Path("benchmark_results.csv"),
        Path("benchmark_system_info.json"),
        Path("benchmark_plot.png"),
    )
    assert live_paths == (
        Path("benchmark_live_results.csv"),
        Path("benchmark_live_system_info.json"),
        Path("benchmark_live_plot.png"),
    )
    assert uneven_paths == (
        Path("benchmark_uneven_results.csv"),
        Path("benchmark_uneven_system_info.json"),
        Path("benchmark_uneven_plot.png"),
    )
    assert set(local_paths).isdisjoint(set(live_paths))
    assert set(local_paths).isdisjoint(set(uneven_paths))


def test_live_mode_skips_oversized_batches_without_internet(
    tmp_path: Path,
    local_server: LocalServerHandle,
    capsys: pytest.CaptureFixture[str],
) -> None:
    urls_file = tmp_path / "four_urls.txt"
    urls_file.write_text(
        "\n".join(f"{local_server.base_url}/fast/{i}" for i in range(1, 5)) + "\n",
        encoding="utf-8",
    )

    out_csv = tmp_path / "live.csv"
    out_info = tmp_path / "live.json"
    out_plot = tmp_path / "live.png"

    _, rows = run_benchmarks(
        mode="live",
        urls_file=urls_file,
        url_counts=[2, 10],
        worker_counts=[1, 2],
        repetitions=1,
        min_delay=0.0,
        timeout=3.0,
        output_csv=out_csv,
        output_info=out_info,
        output_plot=out_plot,
    )

    captured = capsys.readouterr()
    assert "WARNING: Skipping size 10" in captured.out
    assert {r["url_count"] for r in rows} == {2}
    assert out_csv.exists()
    assert out_info.exists()
    assert out_plot.exists()

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 3
    assert all(float(r["avg_success"]) == 2.0 for r in csv_rows)
    assert all(float(r["avg_errors"]) == 0.0 for r in csv_rows)
