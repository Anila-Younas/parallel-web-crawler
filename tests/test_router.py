"""Router (step 2): route rules, exact output equality, CLI and benchmark columns. Offline."""

from __future__ import annotations

import csv
import warnings
from pathlib import Path
from typing import Any

import pytest

from crawler.common import CSV_FIELDNAMES, UrlEntry, WorkerOversubscriptionWarning
from crawler.parallel import _build_arg_parser, crawl_entries_parallel, main as parallel_main
from crawler.router import RouterConfig, choose_route, looks_dynamic
from crawler.sequential import crawl_entries_sequential
from experiments.compare import EXACT, compare_results
from experiments.run_matrix import main as matrix_main
from experiments.synthetic_site import PRESETS, SyntheticSite, crawl_kwargs_for

SMALL = b"<html><body><p>hi</p></body></html>"
SECTIONS = b"<html><body>" + b"".join(b"<div><p>%d " % i + b"x" * 2000 + b"</p></div>" for i in range(600)) + b"</body></html>"
ONE_TABLE = b"<html><body><table>" + (b"<tr><td>" + b"y" * 2000 + b"</td></tr>") * 600 + b"</table></body></html>"
SPA = b'<html><body><div id="root"></div><script src="app.js"></script></body></html>'


def test_adaptive_rules() -> None:
    cfg = RouterConfig()
    assert choose_route(SMALL, "text/html", cfg) == "inline"
    assert choose_route(SMALL, "application/json", cfg) == "inline"
    assert choose_route(SPA, "text/html", cfg) == "render" and looks_dynamic(SPA)
    assert len(SECTIONS) >= cfg.split_min_bytes and choose_route(SECTIONS, "text/html", cfg) == "split"
    # big but no safe cut points (one table): whole page to the pool
    assert len(ONE_TABLE) >= cfg.split_min_bytes and choose_route(ONE_TABLE, "text/html", cfg) == "pool"
    mid = b"<html><body>" + b"<p>z</p>" * 10_000 + b"</body></html>"
    assert choose_route(mid, "text/html", cfg) == "pool"


def test_static_rule_uses_size_only() -> None:
    cfg = RouterConfig(mode="static", static_threshold_bytes=1000)
    assert choose_route(SMALL, "text/html", cfg) == "inline"
    assert choose_route(SPA, "text/html", cfg) == "inline"
    assert choose_route(SECTIONS, "text/html", cfg) == "pool"


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        RouterConfig(mode="smart")
    with pytest.raises(ValueError):
        RouterConfig(inline_max_bytes=-1)


@pytest.fixture(scope="module")
def tiny_site() -> SyntheticSite:
    with SyntheticSite(PRESETS["tiny"]) as site:
        yield site


@pytest.mark.parametrize("mode", ["static", "adaptive"])
def test_routed_crawl_matches_serial_exactly(tiny_site: SyntheticSite, mode: str) -> None:
    kw = crawl_kwargs_for(tiny_site.spec)
    entries = [UrlEntry(i + 1, u) for i, u in enumerate(tiny_site.seed_urls())]
    ref = crawl_entries_sequential(entries, frontier_mode="level", **kw)
    stats: dict[str, Any] = {}
    cfg = RouterConfig(mode=mode, inline_max_bytes=10_000, static_threshold_bytes=10_000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WorkerOversubscriptionWarning)
        res = crawl_entries_parallel(entries, max_workers=3, parse_mode="thread", parse_workers=2,
                                     router=cfg, run_stats=stats, **kw)
    assert compare_results(ref, res, level=EXACT) == []
    counts = stats["route_counts"]
    assert counts.get("inline", 0) > 0 and counts.get("pool", 0) > 0
    ok = [r for r in res if r.page_type and not r.error]
    assert sum(counts.values()) == sum(1 for r in res if r.route)
    assert all(r.route in ("inline", "pool", "split", "render") for r in ok)
    assert 0 < stats["utilization"] <= 1.0 + 1e-9


def test_cli_route_flag(tmp_path: Path, tiny_site: SyntheticSite) -> None:
    with pytest.raises(SystemExit):
        _build_arg_parser().parse_args(["x.txt", "--route", "bogus"])
    with pytest.raises(SystemExit):
        parallel_main(["x.txt", "--route", "adaptive"])  # needs a parse pool
    urls = tmp_path / "urls.txt"
    urls.write_text("\n".join(tiny_site.seed_urls()), encoding="utf-8")
    out = tmp_path / "out.csv"
    rc = parallel_main([str(urls), "-w", "2", "--parse-mode", "thread", "--route", "adaptive",
                        "--route-inline-max-bytes", "10000", "--no-robots", "-o", str(out)])
    assert rc == 0
    with out.open(encoding="utf-8", newline="") as h:
        reader = csv.DictReader(h)
        assert list(reader.fieldnames or []) == list(CSV_FIELDNAMES) and CSV_FIELDNAMES[-1] == "route"
        assert {r["route"] for r in reader} - {""} <= {"inline", "pool", "split", "render"}


def test_matrix_router_variants_record_routes_and_memory(tmp_path: Path) -> None:
    out = tmp_path / "r"
    argv = ["--sizes", "tiny", "--reps", "1", "--workers", "2", "--out", str(out),
            "--variants", "seq", "hybrid-static", "hybrid-adaptive"]
    assert matrix_main(argv) == 0
    with (out / "raw_runs.csv").open(encoding="utf-8", newline="") as h:
        raw = {r["variant"]: r for r in csv.DictReader(h)}
    for v in ("hybrid-static", "hybrid-adaptive"):
        assert raw[v]["verified"] == "PASS-exact"
        assert "inline=" in raw[v]["routes"]
        assert float(raw[v]["peak_rss_mb"]) > 0 and float(raw[v]["utilization"]) > 0
