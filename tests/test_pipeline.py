"""Offline tests for --parse-mode thread|process (hybrid fetch -> parse pipeline)."""

from __future__ import annotations

import os
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import pytest

import crawler.parallel as parallel_mod
import crawler.pipeline as pipeline_mod
from crawler.common import UrlEntry, WorkerOversubscriptionWarning
from crawler.events import EventEmitter
from crawler.parallel import _build_arg_parser, crawl_entries_parallel
from crawler.parser_backend import BACKENDS, decision_reason, lxml_keeps_gil_disabled, select_parser
from crawler.sequential import crawl_entries_sequential
from experiments.compare import EXACT, SET, compare_results
from experiments.synthetic_site import PRESETS, SyntheticSite, crawl_kwargs_for
from tests.conftest import LocalServerHandle


@pytest.fixture(scope="module")
def tiny_site() -> SyntheticSite:
    with SyntheticSite(PRESETS["tiny"]) as site:
        yield site


def _entries(site: SyntheticSite) -> list[UrlEntry]:
    return [UrlEntry(id=i + 1, url=u) for i, u in enumerate(site.seed_urls())]


def _par(entries: list[UrlEntry], **kw: Any) -> list[Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WorkerOversubscriptionWarning)
        return crawl_entries_parallel(entries, **kw)


@pytest.mark.parametrize("parse_mode", ["thread", "process"])
@pytest.mark.parametrize("schedule", ["dynamic", "static-chunks", "largest-first"])
def test_hybrid_level_bfs_matches_serial_exactly(tiny_site: SyntheticSite, parse_mode: str, schedule: str) -> None:
    kw = crawl_kwargs_for(tiny_site.spec)
    entries = _entries(tiny_site)
    ref = crawl_entries_sequential(entries, **kw)
    res = _par(entries, max_workers=4, parse_mode=parse_mode, parse_workers=2, schedule=schedule, **kw)
    assert compare_results(ref, res, level=EXACT) == []


@pytest.mark.parametrize("parse_mode", ["thread", "process"])
def test_hybrid_streaming_is_set_equal(tiny_site: SyntheticSite, parse_mode: str) -> None:
    kw = crawl_kwargs_for(tiny_site.spec)
    entries = _entries(tiny_site)
    ref = crawl_entries_sequential(entries, **kw)
    res = _par(
        entries, max_workers=4, parse_mode=parse_mode, parse_workers=2,
        frontier_mode="streaming", per_host_concurrency=2, **kw,
    )
    assert compare_results(ref, res, level=SET) == []


def test_hybrid_handles_error_routes_like_inline(tmp_path: Path, local_server: LocalServerHandle) -> None:
    urls = [
        "not-a-url",
        f"{local_server.base_url}/missing",
        f"{local_server.base_url}/json",
        f"{local_server.base_url}/blocked",
        f"{local_server.base_url}/very-slow",
        f"{local_server.base_url}/static",
        f"{local_server.base_url}/next-data",
        f"{local_server.base_url}/fast/x",
    ]
    entries = [UrlEntry(id=i + 1, url=u) for i, u in enumerate(urls)]
    kw = dict(timeout=0.5, min_delay=0.0, render_mode="off")
    ref = crawl_entries_sequential(entries, **kw)
    for mode in ("thread", "process"):
        res = _par(entries, max_workers=3, parse_mode=mode, parse_workers=2, **kw)
        assert compare_results(ref, res, level=EXACT) == [], mode


def test_process_mode_reports_stage_timings_and_pool_start(tiny_site: SyntheticSite) -> None:
    emitter = EventEmitter(max_history=10_000)
    stats: dict[str, Any] = {}
    res = _par(
        _entries(tiny_site), max_workers=3, parse_mode="process", parse_workers=2,
        run_stats=stats, on_event=emitter, **crawl_kwargs_for(tiny_site.spec),
    )
    events = emitter.history()
    ready = [e for e in events if e["type"] == "parse_pool_ready"]
    assert len(ready) == 1 and ready[0]["parse_workers"] == 2 and ready[0]["startup_ms"] > 0
    parsed = [e for e in events if e["type"] == "task_finished" and "parse_worker" in e]
    assert parsed, "parsed pages must carry stage timings"
    assert all(e["parse_worker"].startswith("pid") for e in parsed)
    assert all(e["queue_wait_ms"] >= 0 and e["ipc_ms"] >= 0 for e in parsed)
    assert os.getpid() not in {int(e["parse_worker"][3:].split("/")[0]) for e in parsed}
    ok = [r for r in res if not r.error]
    assert all(r.parse_worker.startswith("pid") for r in ok)
    assert stats["parse_mode"] == "process" and stats["pool_startup_ms"] > 0
    assert stats["sum_ipc_ms"] > 0 and stats["fallback_parsed"] == 0


def test_bounded_queue_applies_backpressure(tiny_site: SyntheticSite, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = threading.Lock()
    state = {"outstanding": 0, "max": 0}
    real_fetch = parallel_mod.fetch_page
    real_extract = pipeline_mod.extract_full_page_data

    def counting_fetch(*a: Any, **k: Any) -> Any:
        out = real_fetch(*a, **k)
        if not hasattr(out, "error"):  # a FetchedPage waiting to be parsed
            with lock:
                state["outstanding"] += 1
                state["max"] = max(state["max"], state["outstanding"])
        return out

    def slow_extract(*a: Any, **k: Any) -> Any:
        time.sleep(0.03)
        try:
            return real_extract(*a, **k)
        finally:
            with lock:
                state["outstanding"] -= 1

    monkeypatch.setattr(parallel_mod, "fetch_page", counting_fetch)
    monkeypatch.setattr(pipeline_mod, "extract_full_page_data", slow_extract)
    entries = _entries(tiny_site)
    kw = crawl_kwargs_for(tiny_site.spec)
    stats: dict[str, Any] = {}
    res = _par(entries, max_workers=6, parse_mode="thread", parse_workers=1, parse_queue_size=1, run_stats=stats, **kw)
    assert len(res) == len(tiny_site.plan.reachable_ids())
    # Pages fetched but not yet parsed never exceed queue + parse slots + one
    # blocked put per fetch thread: 1 + 1 + 6.
    assert state["max"] <= 8, state
    assert stats["sum_queue_wait_ms"] > 0


def test_process_pool_crash_falls_back_and_completes(
    tiny_site: SyntheticSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    victim = tiny_site.url_of(5)
    monkeypatch.setenv(pipeline_mod.CRASH_ENV, victim)
    emitter = EventEmitter(max_history=10_000)
    entries = _entries(tiny_site)
    kw = crawl_kwargs_for(tiny_site.spec)
    stats: dict[str, Any] = {}
    res = _par(entries, max_workers=3, parse_mode="process", parse_workers=2, run_stats=stats, on_event=emitter, **kw)
    monkeypatch.delenv(pipeline_mod.CRASH_ENV)
    ref = crawl_entries_sequential(entries, **kw)
    assert compare_results(ref, res, level=EXACT) == []
    assert stats["pool_broken"] and "BrokenProcessPool" in stats["pool_broken"]
    assert stats["fallback_parsed"] >= 1
    assert any(e["type"] == "parse_pool_failed" for e in emitter.history())


def test_parse_exception_propagates_without_deadlock(
    tiny_site: SyntheticSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_extract = pipeline_mod.extract_full_page_data
    bad = tiny_site.url_of(6)

    def flaky(raw: bytes, *, base_url: str = "") -> Any:
        if base_url == bad:
            raise ValueError("synthetic parser bug")
        return real_extract(raw, base_url=base_url)

    monkeypatch.setattr(pipeline_mod, "extract_full_page_data", flaky)
    box: dict[str, BaseException] = {}

    def run() -> None:
        try:
            _par(_entries(tiny_site), max_workers=3, parse_mode="thread", parse_workers=2, **crawl_kwargs_for(tiny_site.spec))
        except BaseException as exc:  # noqa: BLE001
            box["exc"] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout=60)
    assert not t.is_alive(), "pipeline deadlocked on a parse exception"
    assert isinstance(box.get("exc"), ValueError)


def test_coordinator_interrupt_shuts_pipeline_down(
    tiny_site: SyntheticSite, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(parallel_mod, "build_next_bfs_frontier", boom)
    box: dict[str, BaseException] = {}

    def run() -> None:
        try:
            _par(_entries(tiny_site), max_workers=3, parse_mode="process", parse_workers=2, **crawl_kwargs_for(tiny_site.spec))
        except BaseException as exc:  # noqa: BLE001
            box["exc"] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout=60)
    assert not t.is_alive(), "shutdown after an interrupt must not hang"
    assert isinstance(box.get("exc"), KeyboardInterrupt)
    deadline = time.time() + 10
    while time.time() < deadline and any(th.name == "parse-dispatcher" for th in threading.enumerate()):
        time.sleep(0.05)
    assert not any(th.name == "parse-dispatcher" for th in threading.enumerate())


def test_validation_and_cli_flags() -> None:
    with pytest.raises(ValueError, match="parse_mode"):
        crawl_entries_parallel([UrlEntry(1, "http://x/")], parse_mode="gpu")
    with pytest.raises(ValueError, match="stability-check"):
        crawl_entries_parallel([UrlEntry(1, "http://x/")], parse_mode="process", stability_check=True)
    with pytest.raises(ValueError, match="parse_queue_size"):
        crawl_entries_parallel([UrlEntry(1, "http://x/")], parse_mode="thread", parse_queue_size=0)
    args = _build_arg_parser().parse_args(
        ["urls.txt", "--parse-mode", "process", "--parse-workers", "6", "--parse-queue-size", "8"]
    )
    assert (args.parse_mode, args.parse_workers, args.parse_queue_size) == ("process", 6, 8)
    default = _build_arg_parser().parse_args(["urls.txt"])
    assert default.parse_mode == "inline" and default.parse_workers is None


def test_parser_backend_selection() -> None:
    assert select_parser() in BACKENDS
    assert os.environ["CRAWLER_HTML_PARSER"] == select_parser()
    assert decision_reason()
    # On a GIL build importing lxml cannot "keep the GIL disabled".
    import sys

    if getattr(sys, "_is_gil_enabled", lambda: True)():
        assert lxml_keeps_gil_disabled() is False


# -- pre-started ("warm") parse pool ------------------------------------------------


@pytest.mark.parametrize("parse_mode", ["thread", "process"])
def test_prestarted_pool_matches_serial_and_is_not_shut_down(tiny_site: SyntheticSite, parse_mode: str) -> None:
    kw = crawl_kwargs_for(tiny_site.spec)
    entries = _entries(tiny_site)
    reference = crawl_entries_sequential(entries, frontier_mode="level", **kw)
    pool, startup_ms = pipeline_mod.start_parse_pool(parse_mode, 2)
    try:
        assert startup_ms > 0
        for _ in range(2):  # the same caller-owned pool serves two crawls in a row
            stats: dict[str, Any] = {}
            emitter = EventEmitter(max_history=10_000)
            res = _par(entries, max_workers=3, parse_mode=parse_mode, parse_workers=2,
                       parse_pool=pool, run_stats=stats, on_event=emitter, **kw)
            assert compare_results(reference, res, level=EXACT) == []
            assert stats["pool_prestarted"] is True and stats["pool_startup_ms"] == 0.0
            assert stats["fallback_parsed"] == 0
            ready = [e for e in emitter.history() if e["type"] == "parse_pool_ready"]
            assert len(ready) == 1 and ready[0]["prestarted"] is True
        assert pool.submit(pipeline_mod.warm_parse_worker).result(timeout=60) > 0  # still usable
    finally:
        pool.shutdown(wait=True)


def test_cold_pool_reports_startup_and_is_owned_by_pipeline(tiny_site: SyntheticSite) -> None:
    stats: dict[str, Any] = {}
    _par(_entries(tiny_site), max_workers=2, parse_mode="thread", parse_workers=2,
         run_stats=stats, **crawl_kwargs_for(tiny_site.spec))
    assert stats["pool_prestarted"] is False and stats["pool_startup_ms"] > 0


def test_prestarted_pool_validation() -> None:
    with pytest.raises(ValueError):
        pipeline_mod.start_parse_pool("inline", 2)
    with pytest.raises(ValueError):
        pipeline_mod.start_parse_pool("thread", 0)
    pool, _ = pipeline_mod.start_parse_pool("thread", 2)
    try:
        entries = [UrlEntry(1, "http://127.0.0.1:9/")]
        with pytest.raises(ValueError, match="needs parse_mode"):
            _par(entries, parse_mode="inline", parse_pool=pool)
        with pytest.raises(ValueError, match="expected process with 2"):
            _par(entries, parse_mode="process", parse_workers=2, parse_pool=pool)
        with pytest.raises(ValueError, match="expected thread with 3"):
            _par(entries, parse_mode="thread", parse_workers=3, parse_pool=pool)
    finally:
        pool.shutdown(wait=True)


def test_backpressure_sweep_tiny(tmp_path: Path) -> None:
    from experiments.backpressure import main as bp_main

    assert bp_main(["--size", "tiny", "--queues", "1", "1000", "--mixes", "3x1", "--reps", "1", "--out", str(tmp_path)]) == 0
    import csv as _csv

    rows = list(_csv.DictReader((tmp_path / "raw.csv").open(encoding="utf-8")))
    assert len(rows) == 2 and all(r["verified"] == "PASS-exact" for r in rows)
    q1 = next(r for r in rows if r["queue_size"] == "1")
    assert int(q1["max_queue_depth"]) <= 1 and float(q1["put_blocked_s"]) >= 0
