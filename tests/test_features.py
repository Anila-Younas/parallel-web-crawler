"""Comprehensive offline tests for extraction, BFS, dynamic detection, snapshots, and sizing."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import pytest

from crawler.common import CSV_FIELDNAMES
from crawler.parallel import crawl_parallel
from crawler.render import is_playwright_available
from crawler.sequential import crawl_sequential
from tests.conftest import LocalServerHandle


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert list(reader.fieldnames or []) == list(CSV_FIELDNAMES)
        return list(reader)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _assert_seq_par_match(seq_csv: Path, par_csv: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    seq_rows = _read_csv(seq_csv)
    par_rows = _read_csv(par_csv)
    assert len(seq_rows) == len(par_rows)
    skip_timing_cols = {"fetch_duration", "fetch_ms", "parse_ms", "worker", "crawled_at"}
    for s_row, p_row in zip(seq_rows, par_rows):
        for col in CSV_FIELDNAMES:
            if col in skip_timing_cols:
                continue
            assert s_row[col] == p_row[col], (
                f"Mismatch for col '{col}' id={s_row['id']}: seq={s_row[col]!r} vs par={p_row[col]!r}"
            )
    return seq_rows, par_rows


def test_full_extraction_jsonl_and_save_html(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(f"{local_server.base_url}/static\n", encoding="utf-8")

    seq_csv = tmp_path / "seq.csv"
    par_csv = tmp_path / "par.csv"
    seq_jsonl = tmp_path / "seq_pages.jsonl"
    par_jsonl = tmp_path / "par_pages.jsonl"
    seq_html_dir = tmp_path / "seq_pages"
    par_html_dir = tmp_path / "par_pages"

    crawl_sequential(
        urls_file,
        seq_csv,
        pages_jsonl_path=seq_jsonl,
        save_html=True,
        html_dir=seq_html_dir,
        min_delay=0.0,
    )
    crawl_parallel(
        urls_file,
        par_csv,
        max_workers=2,
        pages_jsonl_path=par_jsonl,
        save_html=True,
        html_dir=par_html_dir,
        min_delay=0.0,
    )

    _, par_rows = _assert_seq_par_match(seq_csv, par_csv)
    row = par_rows[0]
    assert row["title"] == "Static Article"
    assert row["meta_description"] == "Full static HTML content"
    assert row["canonical_url"] == f"{local_server.base_url}/static"
    assert row["html_lang"] == "en"
    assert row["h1_count"] == "1"
    assert row["h2_count"] == "1"
    assert row["h3_count"] == "1"
    assert int(row["word_count"]) > 20
    assert row["image_count"] == "1"
    assert row["page_type"] == "static"
    assert row["truncated"] == "False"

    seq_recs = _read_jsonl(seq_jsonl)
    par_recs = _read_jsonl(par_jsonl)
    assert len(seq_recs) == 1 and len(par_recs) == 1
    rec = par_recs[0]
    assert rec["h1"] == ["Main Heading"]
    assert rec["h2"] == ["Sub Heading"]
    assert rec["h3"] == ["Minor Heading"]
    assert "unused = 1" not in str(rec["text"])
    assert rec["links"] == [
        {"url": f"{local_server.base_url}/site/a", "text": "Internal Link", "internal": True},
        {"url": "https://external.example.com/ref", "text": "External Link", "internal": False},
    ]
    assert rec["images"] == [
        {"src": f"{local_server.base_url}/img/logo.png", "alt": "Site Logo"}
    ]
    assert (seq_html_dir / "0001.html").is_file()
    assert (par_html_dir / "0001.html").is_file()


def test_bfs_depth_max_pages_same_domain_and_cycles(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    urls_file = tmp_path / "seed.txt"
    urls_file.write_text(f"{local_server.base_url}/site/index\n", encoding="utf-8")

    # Depth 2: index -> a -> b (skips #section1, .pdf, external.example.com, and cycles)
    seq_csv = tmp_path / "seq_d2.csv"
    par_csv = tmp_path / "par_d2.csv"
    seq_res = crawl_sequential(
        urls_file,
        seq_csv,
        pages_jsonl_path=tmp_path / "seq_d2.jsonl",
        max_depth=2,
        max_pages=20,
        same_domain=True,
        min_delay=0.0,
    )
    par_res = crawl_parallel(
        urls_file,
        par_csv,
        max_workers=4,
        pages_jsonl_path=tmp_path / "par_d2.jsonl",
        max_depth=2,
        max_pages=20,
        same_domain=True,
        min_delay=0.0,
    )

    _assert_seq_par_match(seq_csv, par_csv)
    expected_urls = [
        f"{local_server.base_url}/site/index",
        f"{local_server.base_url}/site/a",
        f"{local_server.base_url}/site/b",
    ]
    assert [r.url for r in seq_res] == expected_urls
    assert [r.url for r in par_res] == expected_urls
    assert [r.depth for r in par_res] == [0, 1, 2]
    assert par_res[1].parent_url == f"{local_server.base_url}/site/index"
    assert par_res[2].parent_url == f"{local_server.base_url}/site/a"

    # Depth 3 with max_pages=2 stops cleanly at 2 pages.
    capped_csv = tmp_path / "par_cap.csv"
    capped_res = crawl_parallel(
        urls_file,
        capped_csv,
        max_workers=2,
        pages_jsonl_path=tmp_path / "par_cap.jsonl",
        max_depth=3,
        max_pages=2,
        same_domain=True,
        min_delay=0.0,
    )
    assert len(capped_res) == 2


def test_dynamic_detection_and_embedded_state_extraction(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    urls_file = tmp_path / "dyn.txt"
    urls_file.write_text(
        f"{local_server.base_url}/static\n"
        f"{local_server.base_url}/js-app\n"
        f"{local_server.base_url}/next-data\n",
        encoding="utf-8",
    )

    seq_csv = tmp_path / "seq.csv"
    par_csv = tmp_path / "par.csv"
    seq_res = crawl_sequential(
        urls_file,
        seq_csv,
        pages_jsonl_path=tmp_path / "seq.jsonl",
        render_mode="auto",
        min_delay=0.0,
    )
    par_res = crawl_parallel(
        urls_file,
        par_csv,
        max_workers=3,
        pages_jsonl_path=tmp_path / "par.jsonl",
        render_mode="auto",
        min_delay=0.0,
    )

    _assert_seq_par_match(seq_csv, par_csv)
    assert seq_res[0].page_type == "static"
    assert seq_res[2].page_type == "dynamic_suspected"
    assert "Embedded Next.js Article" in seq_res[2].text
    assert "Hydrated state extracted directly without a browser." in seq_res[2].text
    if not is_playwright_available():
        assert par_res[1].page_type == "dynamic_suspected"


@pytest.mark.skipif(
    not is_playwright_available(),
    reason="Playwright optional dependency not installed",
)
def test_playwright_render_js_app(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    urls_file = tmp_path / "js.txt"
    urls_file.write_text(f"{local_server.base_url}/js-app\n", encoding="utf-8")
    res = crawl_parallel(
        urls_file,
        tmp_path / "render.csv",
        pages_jsonl_path=tmp_path / "render.jsonl",
        max_workers=2,
        render_mode="auto",
        min_delay=0.0,
    )
    assert res[0].page_type == "dynamic_rendered"
    assert "Rendered dynamic content injected by JavaScript" in res[0].text


def test_normalized_hash_snapshots_304_and_stability_check(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    urls_file = tmp_path / "snap.txt"
    urls_file.write_text(
        f"{local_server.base_url}/volatile\n"
        f"{local_server.base_url}/changing\n"
        f"{local_server.base_url}/etag\n",
        encoding="utf-8",
    )

    snap_seq = tmp_path / "snaps_seq"
    snap_par = tmp_path / "snaps_par"

    # Run 1: all URLs should be new.
    s1 = crawl_sequential(
        urls_file,
        tmp_path / "s1.csv",
        pages_jsonl_path=tmp_path / "s1.jsonl",
        snapshot_dir=snap_seq,
        min_delay=0.0,
    )
    p1 = crawl_parallel(
        urls_file,
        tmp_path / "p1.csv",
        max_workers=3,
        pages_jsonl_path=tmp_path / "p1.jsonl",
        snapshot_dir=snap_par,
        min_delay=0.0,
    )
    assert [r.change_status for r in s1] == ["new", "new", "new"]
    assert [r.change_status for r in p1] == ["new", "new", "new"]

    # Run 2: /volatile stays unchanged (normalized hash ignores timestamp/nonce/views),
    # /changing is changed, and /etag returns 304 -> unchanged.
    s2 = crawl_sequential(
        urls_file,
        tmp_path / "s2.csv",
        pages_jsonl_path=tmp_path / "s2.jsonl",
        snapshot_dir=snap_seq,
        min_delay=0.0,
    )
    p2 = crawl_parallel(
        urls_file,
        tmp_path / "p2.csv",
        max_workers=3,
        pages_jsonl_path=tmp_path / "p2.jsonl",
        snapshot_dir=snap_par,
        min_delay=0.0,
    )
    assert [r.change_status for r in s2] == ["unchanged", "changed", "unchanged"]
    assert [r.change_status for r in p2] == ["unchanged", "changed", "unchanged"]
    assert s2[2].status == 304 and p2[2].status == 304

    changes_rows = list(
        csv.DictReader((tmp_path / "changes.csv").open("r", encoding="utf-8"))
    )
    assert [r["change_status"] for r in changes_rows] == [
        "unchanged",
        "changed",
        "unchanged",
    ]
    assert int(changes_rows[1]["added_lines"]) >= 1

    # Stability check on /volatile (noise only) vs /changing (real content changes).
    stab_file = tmp_path / "stab.txt"
    stab_file.write_text(
        f"{local_server.base_url}/volatile\n{local_server.base_url}/changing\n",
        encoding="utf-8",
    )
    stab_seq = crawl_sequential(
        stab_file,
        tmp_path / "stab_s.csv",
        pages_jsonl_path=tmp_path / "stab_s.jsonl",
        stability_check=True,
        stability_delay=0.05,
        min_delay=0.0,
    )
    stab_par = crawl_parallel(
        stab_file,
        tmp_path / "stab_p.csv",
        max_workers=2,
        pages_jsonl_path=tmp_path / "stab_p.jsonl",
        stability_check=True,
        stability_delay=0.05,
        min_delay=0.0,
    )
    assert [r.volatile for r in stab_seq] == [False, True]
    assert [r.volatile for r in stab_par] == [False, True]


def test_max_bytes_truncation_and_slow_drip_deadline(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    huge_file = tmp_path / "huge.txt"
    huge_file.write_text(f"{local_server.base_url}/huge\n", encoding="utf-8")

    cap = 32 * 1024
    seq_res = crawl_sequential(
        huge_file,
        tmp_path / "huge_s.csv",
        pages_jsonl_path=tmp_path / "huge_s.jsonl",
        max_bytes=cap,
        timeout=5.0,
        min_delay=0.0,
    )
    par_res = crawl_parallel(
        huge_file,
        tmp_path / "huge_p.csv",
        max_workers=2,
        pages_jsonl_path=tmp_path / "huge_p.jsonl",
        max_bytes=cap,
        timeout=5.0,
        min_delay=0.0,
    )
    _assert_seq_par_match(tmp_path / "huge_s.csv", tmp_path / "huge_p.csv")
    assert seq_res[0].truncated is True and par_res[0].truncated is True
    assert seq_res[0].title == "Huge Stream"
    assert len(par_res[0].text) <= cap
    assert par_res[0].page_size_bytes == 50 * 1024 * 1024

    # Slow-drip sends chunks every 80ms for ~2.4s; total deadline=0.35s must abort promptly.
    drip_file = tmp_path / "drip.txt"
    drip_file.write_text(f"{local_server.base_url}/slow-drip\n", encoding="utf-8")
    t0 = time.perf_counter()
    drip_seq = crawl_sequential(
        drip_file,
        tmp_path / "drip_s.csv",
        pages_jsonl_path=tmp_path / "drip_s.jsonl",
        timeout=0.35,
        min_delay=0.0,
    )
    drip_par = crawl_parallel(
        drip_file,
        tmp_path / "drip_p.csv",
        max_workers=2,
        pages_jsonl_path=tmp_path / "drip_p.jsonl",
        timeout=0.35,
        min_delay=0.0,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert "timed out" in drip_seq[0].error.lower()
    assert "timed out" in drip_par[0].error.lower()


def test_scheduling_strategies_produce_identical_results(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    urls_file = tmp_path / "sizes.txt"
    urls_file.write_text(
        "\n".join(
            [
                f"{local_server.base_url}/small",
                f"{local_server.base_url}/medium",
                f"{local_server.base_url}/big",
                f"{local_server.base_url}/small",  # deduped
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    seq_csv = tmp_path / "seq.csv"
    crawl_sequential(
        urls_file,
        seq_csv,
        pages_jsonl_path=tmp_path / "seq.jsonl",
        max_bytes=6 * 1024 * 1024,
        min_delay=0.0,
    )

    size_hints = {
        f"{local_server.base_url}/small": 200,
        f"{local_server.base_url}/medium": 200_000,
        f"{local_server.base_url}/big": 5_000_000,
    }

    for sched in ("static-chunks", "dynamic", "largest-first"):
        par_csv = tmp_path / f"par_{sched}.csv"
        crawl_parallel(
            urls_file,
            par_csv,
            max_workers=3,
            pages_jsonl_path=tmp_path / f"par_{sched}.jsonl",
            max_bytes=6 * 1024 * 1024,
            schedule=sched,
            size_hints=size_hints,
            min_delay=0.0,
        )
        _assert_seq_par_match(seq_csv, par_csv)
