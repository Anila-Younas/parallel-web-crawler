"""Offline tests for crawler/events.py and engine event emission."""

from __future__ import annotations

from pathlib import Path

from crawler.events import EventEmitter
from crawler.parallel import crawl_parallel
from crawler.sequential import crawl_sequential
from tests.conftest import LocalServerHandle


def test_events_emitted_and_results_unchanged_when_none(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        f"{local_server.base_url}/fast/1\n"
        f"{local_server.base_url}/fast/2\n"
        f"{local_server.base_url}/changing\n",
        encoding="utf-8",
    )

    # Baseline with on_event=None
    res_none_seq = crawl_sequential(
        urls_file,
        tmp_path / "none_seq.csv",
        pages_jsonl_path=tmp_path / "none_seq.jsonl",
        snapshot_dir=tmp_path / "snap_none",
        min_delay=0.0,
        on_event=None,
    )
    res_none_par = crawl_parallel(
        urls_file,
        tmp_path / "none_par.csv",
        max_workers=2,
        pages_jsonl_path=tmp_path / "none_par.jsonl",
        min_delay=0.0,
        on_event=None,
    )

    emitter_seq = EventEmitter()
    res_evt_seq = crawl_sequential(
        urls_file,
        tmp_path / "evt_seq.csv",
        pages_jsonl_path=tmp_path / "evt_seq.jsonl",
        snapshot_dir=tmp_path / "snap_evt",
        min_delay=0.0,
        on_event=emitter_seq,
    )
    emitter_par = EventEmitter()
    res_evt_par = crawl_parallel(
        urls_file,
        tmp_path / "evt_par.csv",
        max_workers=2,
        pages_jsonl_path=tmp_path / "evt_par.jsonl",
        min_delay=0.05,
        on_event=emitter_par,
    )

    assert [r.url for r in res_none_seq] == [r.url for r in res_evt_seq]
    assert [r.url for r in res_none_par] == [r.url for r in res_evt_par]

    seq_types = [e["type"] for e in emitter_seq.history()]
    assert "run_started" in seq_types
    assert seq_types.count("task_started") == 3
    assert seq_types.count("task_finished") == 3
    assert "frontier_stats" in seq_types
    assert "change_detected" in seq_types
    assert "run_finished" in seq_types

    par_events = emitter_par.history()
    par_types = [e["type"] for e in par_events]
    assert par_types[0] == "run_started"
    assert par_types.count("task_started") == 3
    assert par_types.count("task_finished") == 3
    assert "host_delay" in par_types
    assert par_types[-1] == "run_finished"

    finished = next(e for e in par_events if e["type"] == "run_finished")
    assert "utilization" in finished
    assert "imbalance" in finished
    assert "per_worker_busy_s" in finished
