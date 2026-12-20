"""Tests for the configurable parallel worker limit (replaces the old hard cap of 8)."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pytest

from crawler.common import (
    ABSOLUTE_MAX_WORKERS,
    UrlEntry,
    WorkerOversubscriptionWarning,
    validate_worker_count,
)
from crawler.parallel import crawl_entries_parallel, main as parallel_main
from crawler.sequential import crawl_entries_sequential
from tests.conftest import LocalServerHandle


def test_validate_worker_count_bounds() -> None:
    assert ABSOLUTE_MAX_WORKERS == 64
    assert validate_worker_count(1) is None
    with pytest.raises(ValueError, match="at least 1"):
        validate_worker_count(0)
    with pytest.raises(ValueError, match="exceeds the configured limit 64"):
        validate_worker_count(65)
    with pytest.raises(ValueError, match="exceeds the configured limit 6"):
        validate_worker_count(7, limit=6)
    with pytest.raises(ValueError, match="worker limit must be between 1 and 64"):
        validate_worker_count(4, limit=65)
    with pytest.raises(ValueError, match="worker limit must be between 1 and 64"):
        validate_worker_count(1, limit=0)


def test_oversubscription_message_only_above_cpu_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert validate_worker_count(4) is None
    msg = validate_worker_count(5)
    assert msg is not None and "os.cpu_count()=4" in msg


@pytest.mark.parametrize("workers", [10, 12])
def test_parallel_accepts_more_than_eight_workers_and_matches_sequential(
    local_server: LocalServerHandle, workers: int
) -> None:
    entries = [
        UrlEntry(id=i, url=f"{local_server.base_url}/fast/w{i}") for i in range(1, 15)
    ]
    seq = crawl_entries_sequential(entries, timeout=3.0, min_delay=0.0)
    with warnings.catch_warnings():
        # The host may have fewer logical CPUs than `workers`; that only warns.
        warnings.simplefilter("ignore", WorkerOversubscriptionWarning)
        par = crawl_entries_parallel(
            entries, max_workers=workers, timeout=3.0, min_delay=0.0
        )
    assert [(r.id, r.url, r.status, r.title, r.link_count) for r in par] == [
        (r.id, r.url, r.status, r.title, r.link_count) for r in seq
    ]


def test_parallel_warns_above_cpu_count_and_rejects_above_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    with pytest.warns(WorkerOversubscriptionWarning, match="os.cpu_count\\(\\)=2"):
        assert crawl_entries_parallel([], max_workers=3) == []
    with pytest.raises(ValueError, match="exceeds the configured limit"):
        crawl_entries_parallel([], max_workers=65)
    with pytest.raises(ValueError, match="exceeds the configured limit 4"):
        crawl_entries_parallel([], max_workers=5, worker_limit=4)


def test_cli_worker_limit_validation_and_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    urls = tmp_path / "empty.txt"
    urls.write_text("\n", encoding="utf-8")
    out_csv = tmp_path / "out.csv"

    with pytest.raises(SystemExit):
        parallel_main([str(urls), "-o", str(out_csv), "--workers", "65"])
    with pytest.raises(SystemExit):
        parallel_main(
            [str(urls), "-o", str(out_csv), "--workers", "9", "--worker-limit", "8"]
        )

    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    assert parallel_main([str(urls), "-o", str(out_csv), "--workers", "12"]) == 0
    err = capsys.readouterr().err
    assert "WARNING: --workers=12 exceeds os.cpu_count()=2" in err
