"""Phase 4: intra-page divide-and-conquer extraction. Offline."""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest

from crawler.common import UrlEntry, WorkerOversubscriptionWarning, extract_full_page_data
from crawler.intrapage import extract_split, split_html, split_points
from crawler.parallel import crawl_entries_parallel, main as parallel_main
from crawler.sequential import crawl_entries_sequential
from experiments.compare import EXACT, compare_results
from experiments.intrapage_crossover import make_page
from experiments.synthetic_site import PRESETS, SyntheticSite, crawl_kwargs_for

FILLER = " ".join(f"word{i}" for i in range(80))


def _doc(body: str, head: str = "<title>T</title>") -> str:
    return f'<!doctype html><html lang="en"><head>{head}</head><body>{body}</body></html>'


CASES = {
    "flat blocks": _doc("".join(f"<div><h2>H{i}</h2><p>{FILLER} <a href='/a{i}'>a{i}</a></p></div>" for i in range(12))),
    "nested main": _doc("<header><a href='/'>home</a></header><main>" + "".join(f"<section><p>{FILLER}</p><img src='/i{i}.png' alt='i{i}'></section>" for i in range(10)) + "</main>"),
    "script with markup": _doc("".join(f"<div><p>{FILLER}</p><script>var s = '</div><div>';</script></div>" for i in range(8))),
    "comments": _doc("".join(f"<!-- <div> --><div><p>{FILLER}</p></div>" for i in range(8))),
    "table": _doc("<table>" + "".join(f"<tr><td>{FILLER}</td><td><a href='/t{i}'>t</a></td></tr>" for i in range(10)) + "</table>"),
    "unclosed p": _doc("".join(f"<p>{FILLER} <a href='/u{i}'>u</a>" for i in range(10))),
    "stray end tags": _doc("".join(f"<div><p>{FILLER}</p></span></div></em>" for i in range(8))),
    "inline wrapper": _doc("<b>" + "".join(f"<div><p>{FILLER}</p></div>" for i in range(8)) + "</b>"),
    "lists": _doc("<ul>" + "".join(f"<li><a href='/l{i}'>{FILLER}</a></li>" for i in range(10)) + "</ul>"),
    "meta and canonical in body": _doc(
        "".join(f"<div><p>{FILLER}</p></div>" for i in range(6))
        + "<meta name='description' content='late'><link rel='canonical' href='/c'><title>late</title>",
        head="",
    ),
    "embedded json": _doc(
        "".join(f"<div><p>{FILLER}</p></div>" for i in range(6))
        + '<script type="application/ld+json">{"name": "json text here"}</script>'
        + "".join(f"<div><h1>h{i}</h1><p>{FILLER}</p></div>" for i in range(6))
    ),
    "self closing and void": _doc("".join(f"<div><br/><hr><input value='x'/><p>{FILLER}</p></div>" for i in range(8))),
    "attribute with gt": _doc("".join(f"<div data-x='a>b'><p>{FILLER}</p></div>" for i in range(8))),
    "little text (merge refused)": _doc("<div id='__next'></div>" + "<div><p>hi</p></div>" * 5 + "<script src='/app.js'></script>"),
    "no body tag": "<p>" + FILLER + "</p>" * 3,
}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("k", [2, 3, 8])
def test_split_extraction_equals_whole_page(name: str, k: int) -> None:
    html = CASES[name]
    ref = extract_full_page_data(html.encode("utf-8"), base_url="http://h/x")
    got, used = extract_split(html.encode("utf-8"), base_url="http://h/x", max_chunks=k)
    assert got == ref
    assert 1 <= used <= k


def test_split_points_respect_unsafe_containers() -> None:
    _, cuts = split_points(CASES["table"])
    assert cuts == [CASES["table"].index("<table>")]  # nothing inside the table
    _, cuts = split_points(CASES["inline wrapper"])
    assert len(cuts) == 1  # only before <b>
    assert split_points(CASES["no body tag"]) is None
    assert split_html(CASES["flat blocks"], 1) is None


def test_chunks_reassemble_to_document_and_are_balanced() -> None:
    html = make_page(256 * 1024).decode()
    chunks = split_html(html, 4)
    assert chunks is not None and len(chunks) == 4
    assert "".join(chunks) == html
    sizes = [len(c) for c in chunks]
    assert max(sizes) < 2 * (len(html) / 4)


def test_split_uses_executor_and_matches(tmp_path) -> None:
    page = make_page(128 * 1024)
    with ThreadPoolExecutor(4) as pool:
        got, used = extract_split(page, base_url="http://x/", max_chunks=4, executor=pool)
    assert used == 4 and got == extract_full_page_data(page, base_url="http://x/")


def test_utf8_bytes_with_multibyte_text() -> None:
    html = _doc("".join(f"<div><p>héllo wörld 日本語 {FILLER}</p></div>" for _ in range(8)))
    raw = html.encode("utf-8")
    got, used = extract_split(raw, base_url="http://h/", max_chunks=4)
    assert used == 4 and got == extract_full_page_data(raw, base_url="http://h/")


# -- crawler integration --------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_site():
    with SyntheticSite(PRESETS["tiny"]) as site:
        yield site


@pytest.mark.parametrize("parse_mode", ["thread", "process"])
def test_crawl_with_split_matches_serial_exactly(tiny_site, parse_mode: str) -> None:
    kw = crawl_kwargs_for(tiny_site.spec)
    entries = [UrlEntry(id=i + 1, url=u) for i, u in enumerate(tiny_site.seed_urls())]
    ref = crawl_entries_sequential(entries, **kw)
    stats: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WorkerOversubscriptionWarning)
        res = crawl_entries_parallel(
            entries, max_workers=3, parse_mode=parse_mode, parse_workers=2,
            split_min_bytes=1_000, split_max_chunks=3, run_stats=stats, **kw,
        )
    assert compare_results(ref, res, level=EXACT) == []
    assert stats["split_pages"] > 0 and stats["split_chunks"] >= 2 * stats["split_pages"]
    assert any(r.parse_worker.startswith("split") for r in res)


def test_split_validation(tmp_path) -> None:
    with pytest.raises(ValueError, match="parse-mode"):
        crawl_entries_parallel([UrlEntry(1, "http://127.0.0.1:9/")], split_min_bytes=10)
    with pytest.raises(ValueError, match=">= 0"):
        crawl_entries_parallel([UrlEntry(1, "http://127.0.0.1:9/")], parse_mode="thread", split_min_bytes=-1)
    urls = tmp_path / "u.txt"
    urls.write_text("http://127.0.0.1:9/\n", encoding="utf-8")
    for bad in (["--split-min-bytes", "5"], ["--parse-mode", "thread", "--split-max-chunks", "1"]):
        with pytest.raises(SystemExit):
            parallel_main([str(urls), *bad])


def test_crossover_quick_run(tmp_path) -> None:
    from experiments.intrapage_crossover import main

    out = tmp_path / "ip"
    assert main(["--sizes-kb", "16", "64", "--chunks", "2", "--reps", "1", "--out", str(out)]) == 0
    assert (out / "raw.csv").exists() and (out / "intrapage_crossover.png").stat().st_size > 10_000


def test_split_cli_error_messages(tmp_path, capsys) -> None:
    urls = tmp_path / "u.txt"
    urls.write_text("http://127.0.0.1:9/\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        parallel_main([str(urls), "--split-min-bytes", "5"])
    assert "needs --parse-mode thread or process" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parallel_main([str(urls), "--parse-mode", "thread", "--split-max-chunks", "1"])
    assert "--split-max-chunks must be >= 2" in capsys.readouterr().err


def test_structure_shapes_have_expected_cut_points_and_split_equal() -> None:
    from crawler.common import extract_full_page_data
    from crawler.intrapage import decode_html, extract_split, split_points
    from experiments.intrapage_structure import SHAPES

    cuts = {}
    for name, make in SHAPES.items():
        page = make(64 * 1024)
        assert len(page) >= 64 * 1024
        cuts[name] = len(split_points(decode_html(page))[1])
        data, _ = extract_split(page, base_url="http://x/", max_chunks=3, executor=None)
        assert data == extract_full_page_data(page, base_url="http://x/"), name
    assert cuts["table"] <= 2 < cuts["few-large"] and cuts["sections"] > 50
