"""Tests comparing sequential and parallel crawlers across edge cases."""

from __future__ import annotations

import csv
import socket
import time
from pathlib import Path

from crawler.common import CSV_FIELDNAMES, load_urls
from crawler.parallel import crawl_parallel
from crawler.sequential import crawl_sequential
from tests.conftest import LocalServerHandle


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def _assert_equivalent_csv(seq_csv: Path, par_csv: Path) -> list[dict[str, str]]:
    seq_fields, seq_rows = _read_csv_rows(seq_csv)
    par_fields, par_rows = _read_csv_rows(par_csv)

    assert seq_fields == list(CSV_FIELDNAMES)
    assert par_fields == list(CSV_FIELDNAMES)
    assert len(seq_rows) == len(par_rows)

    deterministic_cols = ("id", "url", "title", "status", "link_count", "error")
    for seq_row, par_row in zip(seq_rows, par_rows):
        for col in deterministic_cols:
            assert seq_row[col] == par_row[col], (
                f"Mismatch in column '{col}' for row id={seq_row['id']}: "
                f"seq={seq_row[col]!r} vs par={par_row[col]!r}"
            )
        assert float(seq_row["fetch_duration"]) >= 0.0
        assert float(par_row["fetch_duration"]) >= 0.0

    return par_rows


def _get_unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_single_url(tmp_path: Path, local_server: LocalServerHandle) -> None:
    urls_file = tmp_path / "one.txt"
    urls_file.write_text(f"{local_server.base_url}/fast/one\n", encoding="utf-8")

    seq_csv = tmp_path / "seq.csv"
    par_csv = tmp_path / "par.csv"

    crawl_sequential(urls_file, seq_csv, timeout=3.0, min_delay=0.0)
    crawl_parallel(urls_file, par_csv, max_workers=4, timeout=3.0, min_delay=0.0)

    rows = _assert_equivalent_csv(seq_csv, par_csv)
    assert len(rows) == 1
    assert rows[0]["id"] == "1"
    assert rows[0]["title"] == "Fast Page one"
    assert rows[0]["status"] == "200"
    assert rows[0]["link_count"] == "2"
    assert rows[0]["error"] == ""


def test_empty_input(tmp_path: Path) -> None:
    urls_file = tmp_path / "empty.txt"
    urls_file.write_text("\n   \n\t\n", encoding="utf-8")

    seq_csv = tmp_path / "seq.csv"
    par_csv = tmp_path / "par.csv"

    seq_results = crawl_sequential(urls_file, seq_csv)
    par_results = crawl_parallel(urls_file, par_csv, max_workers=4)

    assert seq_results == []
    assert par_results == []
    rows = _assert_equivalent_csv(seq_csv, par_csv)
    assert rows == []


def test_repeated_urls_deduplicated_with_stable_ids(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    u1 = f"{local_server.base_url}/fast/alpha"
    u2 = f"{local_server.base_url}/fast/beta"
    urls_file = tmp_path / "dups.txt"
    urls_file.write_text(f"{u1}\n\n{u2}\n{u1}\n  {u2}  \n", encoding="utf-8")

    entries = load_urls(urls_file)
    assert [(e.id, e.url) for e in entries] == [(1, u1), (2, u2)]

    seq_csv = tmp_path / "seq.csv"
    par_csv = tmp_path / "par.csv"
    crawl_sequential(urls_file, seq_csv, timeout=3.0, min_delay=0.0)
    crawl_parallel(urls_file, par_csv, max_workers=2, timeout=3.0, min_delay=0.0)

    rows = _assert_equivalent_csv(seq_csv, par_csv)
    assert [row["id"] for row in rows] == ["1", "2"]
    assert [row["url"] for row in rows] == [u1, u2]


def test_invalid_urls_do_not_stop_crawl(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    valid = f"{local_server.base_url}/fast/ok"
    urls_file = tmp_path / "invalid.txt"
    urls_file.write_text(
        "\n".join(
            [
                "not-a-url",
                "ftp://example.com/resource",
                "http:///missing-host",
                "https://bad host/path",
                "http://example.com:99999/bad-port",
                valid,
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    seq_csv = tmp_path / "seq.csv"
    par_csv = tmp_path / "par.csv"
    crawl_sequential(urls_file, seq_csv, timeout=3.0, min_delay=0.0)
    crawl_parallel(urls_file, par_csv, max_workers=4, timeout=3.0, min_delay=0.0)

    rows = _assert_equivalent_csv(seq_csv, par_csv)
    assert len(rows) == 6
    for idx in range(5):
        assert rows[idx]["status"] == ""
        assert rows[idx]["link_count"] == "0"
        assert rows[idx]["error"].startswith("Invalid URL:")
    assert rows[5]["status"] == "200"
    assert rows[5]["title"] == "Fast Page ok"
    assert rows[5]["error"] == ""


def test_unavailable_pages_and_non_html(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    unused_port = _get_unused_port()
    urls_file = tmp_path / "errors.txt"
    urls_file.write_text(
        "\n".join(
            [
                f"{local_server.base_url}/missing",
                f"{local_server.base_url}/json",
                f"http://127.0.0.1:{unused_port}/unreachable",
                f"{local_server.base_url}/no-title",
                f"{local_server.base_url}/whitespace-title",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    seq_csv = tmp_path / "seq.csv"
    par_csv = tmp_path / "par.csv"
    crawl_sequential(urls_file, seq_csv, timeout=3.0, min_delay=0.0)
    crawl_parallel(urls_file, par_csv, max_workers=4, timeout=3.0, min_delay=0.0)

    rows = _assert_equivalent_csv(seq_csv, par_csv)
    assert len(rows) == 5

    # 1: 404
    assert rows[0]["status"] == "404"
    assert "404" in rows[0]["error"]

    # 2: non-HTML JSON
    assert rows[1]["status"] == "200"
    assert "Non-HTML content-type: application/json" == rows[1]["error"]

    # 3: connection refused / unavailable host
    assert rows[2]["status"] == ""
    assert "connection error" in rows[2]["error"].lower()

    # 4: no-title page counts only <a href=...>
    assert rows[3]["status"] == "200"
    assert rows[3]["title"] == ""
    assert rows[3]["link_count"] == "1"
    assert rows[3]["error"] == ""

    # 5: normalized whitespace title
    assert rows[4]["status"] == "200"
    assert rows[4]["title"] == "Multi Line Title"
    assert rows[4]["link_count"] == "1"
    assert rows[4]["error"] == ""


def test_request_timeout_handled_cleanly(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    urls_file = tmp_path / "timeout.txt"
    urls_file.write_text(
        f"{local_server.base_url}/very-slow\n{local_server.base_url}/fast/after\n",
        encoding="utf-8",
    )

    seq_csv = tmp_path / "seq.csv"
    par_csv = tmp_path / "par.csv"
    crawl_sequential(urls_file, seq_csv, timeout=0.3, min_delay=0.0)
    crawl_parallel(urls_file, par_csv, max_workers=2, timeout=0.3, min_delay=0.0)

    rows = _assert_equivalent_csv(seq_csv, par_csv)
    assert len(rows) == 2
    assert rows[0]["status"] == ""
    assert "timed out" in rows[0]["error"].lower()
    assert rows[1]["status"] == "200"
    assert rows[1]["title"] == "Fast Page after"
    assert rows[1]["error"] == ""


def test_mixed_fast_and_slow_pages_preserve_input_order(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    # Put slow pages BEFORE fast pages so parallel completion order differs
    # from input order, verifying main-thread placement by input ID.
    urls = [
        f"{local_server.base_url}/slow/1",
        f"{local_server.base_url}/fast/2",
        f"{local_server.base_url}/slow/3",
        f"{local_server.base_url}/fast/4",
        f"{local_server.base_url}/missing",
        f"{local_server.base_url}/slow/6",
        f"{local_server.base_url}/fast/7",
        f"{local_server.base_url}/fast/8",
    ]
    urls_file = tmp_path / "mixed.txt"
    urls_file.write_text("\n".join(urls) + "\n", encoding="utf-8")

    seq_csv = tmp_path / "seq.csv"
    par_csv = tmp_path / "par.csv"

    crawl_sequential(urls_file, seq_csv, timeout=3.0, min_delay=0.0)
    crawl_parallel(urls_file, par_csv, max_workers=4, timeout=3.0, min_delay=0.0)

    rows = _assert_equivalent_csv(seq_csv, par_csv)
    assert [int(r["id"]) for r in rows] == list(range(1, len(urls) + 1))
    assert [r["url"] for r in rows] == urls
    assert rows[0]["title"] == "Slow Page 1"
    assert rows[0]["link_count"] == "3"
    assert rows[1]["title"] == "Fast Page 2"
    assert rows[1]["link_count"] == "2"
    assert rows[4]["status"] == "404"


def test_robots_txt_respected_and_polite_delay(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    local_server.clear_history()
    urls_file = tmp_path / "robots.txt"
    urls_file.write_text(
        "\n".join(
            [
                f"{local_server.base_url}/blocked",
                f"{local_server.base_url}/fast/allowed1",
                f"{local_server.base_url}/fast/allowed2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    par_csv = tmp_path / "par.csv"
    start = time.perf_counter()
    crawl_parallel(
        urls_file,
        par_csv,
        max_workers=2,
        timeout=3.0,
        min_delay=0.1,
        respect_robots=True,
    )
    elapsed = time.perf_counter() - start

    _, rows = _read_csv_rows(par_csv)
    assert rows[0]["error"] == "Blocked by robots.txt"
    assert rows[0]["status"] == ""
    assert rows[1]["status"] == "200"
    assert rows[2]["status"] == "200"
    assert "/blocked" not in local_server.requested_paths
    assert "/robots.txt" in local_server.requested_paths
    # Two allowed requests to the same host with min_delay=0.1 must span >= 0.08s
    assert elapsed >= 0.08


def test_bounded_retries_recover_transient_503(
    tmp_path: Path, local_server: LocalServerHandle
) -> None:
    urls_file = tmp_path / "flaky.txt"
    urls_file.write_text(
        f"{local_server.base_url}/flaky/one\n{local_server.base_url}/flaky/two\n",
        encoding="utf-8",
    )

    # With max_retries=0, the first 503 fails immediately.
    local_server.reset_flaky()
    no_retry_csv = tmp_path / "no_retry.csv"
    crawl_sequential(urls_file, no_retry_csv, timeout=3.0, min_delay=0.0, max_retries=0)
    _, no_retry_rows = _read_csv_rows(no_retry_csv)
    assert all(row["status"] == "503" for row in no_retry_rows)

    # With max_retries=1, sequential and parallel both recover to 200.
    local_server.reset_flaky()
    seq_csv = tmp_path / "seq_retry.csv"
    crawl_sequential(urls_file, seq_csv, timeout=3.0, min_delay=0.0, max_retries=1)

    local_server.reset_flaky()
    par_csv = tmp_path / "par_retry.csv"
    crawl_parallel(
        urls_file, par_csv, max_workers=2, timeout=3.0, min_delay=0.0, max_retries=1
    )

    rows = _assert_equivalent_csv(seq_csv, par_csv)
    assert all(row["status"] == "200" for row in rows)
    assert all(row["title"] == "Recovered Page" for row in rows)
    assert all(row["error"] == "" for row in rows)
