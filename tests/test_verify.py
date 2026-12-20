"""Offline tests for verify.py, including the streaming-frontier equivalence claims."""

from __future__ import annotations

from pathlib import Path

import pytest

import verify
from crawler.common import CrawlResult, UrlEntry
from experiments.compare import EXACT, SET, compare_results, normalize_error, results_digest
from experiments.edge_site import EdgeSite


@pytest.fixture(scope="module")
def edge_site() -> EdgeSite:
    with EdgeSite() as site:
        yield site


@pytest.mark.parametrize("case", verify.EDGE_CASES, ids=lambda c: c.__name__)
def test_every_edge_case_passes(case, edge_site: EdgeSite, tmp_path: Path) -> None:
    result = case(edge_site, tmp_path)
    assert result.passed, f"{result.name}: {result.detail}\n" + "\n".join(result.checks)


def test_streaming_claims_are_real_differences(edge_site: EdgeSite, tmp_path: Path) -> None:
    # The two "claim" cases must observe a difference, i.e. EXACT comparison
    # of streaming vs level output fails while SET comparison is the right
    # notion only when limits do not bind.
    entries = [UrlEntry(id=1, url=edge_site.url("/g/s"))]
    kw = verify._edge_kw(max_depth=10, max_pages=1000)
    level = verify._seq(entries, **kw)
    stream = verify._par(entries, 4, frontier_mode="streaming", per_host_concurrency=4, **kw)
    assert compare_results(level, stream, level=SET) == []
    assert compare_results(level, stream, level=EXACT) != []

    bounded = verify._edge_kw(max_depth=10, max_pages=4)
    level_b = verify._seq(entries, **bounded)
    stream_b = verify._par(entries, 4, frontier_mode="streaming", per_host_concurrency=4, **bounded)
    assert compare_results(level_b, stream_b, level=SET) != []


def test_streaming_with_one_slot_per_host_degenerates_to_level_order(edge_site: EdgeSite) -> None:
    # With per_host_concurrency=1 on a single host, pops follow (depth, id)
    # order one at a time, so even the bounded crawl matches level BFS.
    entries = [UrlEntry(id=1, url=edge_site.url("/g/s"))]
    kw = verify._edge_kw(max_depth=10, max_pages=4)
    level = verify._seq(entries, **kw)
    stream = verify._par(entries, 4, frontier_mode="streaming", per_host_concurrency=1, **kw)
    assert compare_results(level, stream, level=SET) == []


def test_compare_detects_field_changes_and_ignores_timing() -> None:
    base = CrawlResult(id=1, url="http://h/a", title="T", status=200, link_count=0, fetch_duration=0.1, error="")
    timing_only = CrawlResult(
        id=1, url="http://h/a", title="T", status=200, link_count=0, fetch_duration=9.9, error="",
        fetch_ms=5.0, parse_ms=7.0, worker="w9",
    )
    assert compare_results([base], [timing_only]) == []
    assert results_digest([base]) == results_digest([timing_only])
    changed = CrawlResult(id=1, url="http://h/a", title="T2", status=200, link_count=0, fetch_duration=0.1, error="")
    assert any("'title'" in p for p in compare_results([base], [changed]))
    assert normalize_error("<obj at 0x1A2b>") == normalize_error("<obj at 0xFFFF>")


def test_verify_quick_cli(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    report = tmp_path / "verify.json"
    assert verify.main(["--quick", "--report", str(report)]) == 0
    out = capsys.readouterr().out
    assert "FAIL" not in out
    assert "synthetic site 'tiny'" in out
    assert report.exists()
