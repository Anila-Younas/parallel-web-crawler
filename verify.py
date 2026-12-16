"""Verify that parallel crawls produce the same output as the serial crawler.

Usage::

    py -3.14 verify.py                     # boundary cases + small + large site
    py -3.14 verify.py --sizes small       # skip the (slow, ~1 min serial) large site
    py -3.14 verify.py --quick             # boundary cases + tiny site (used by tests)
    py -3.14 verify.py --report results/verify_report.json

Comparison rules (experiments/compare.py):
* Timing and worker fields are ignored (fetch_duration, fetch_ms, parse_ms,
  worker, crawled_at, etag/last_modified, change_status, volatile).
* ``exact``: ordered record lists must match on url, final_url, status,
  title, content_hash, sha256(text), links (url/text/internal), images,
  headings, word/link counts, page size, page_type, normalized error, and the
  BFS id, depth and parent_url. Required for every level-BFS configuration
  (any p, any schedule): the coordinator rebuilds each BFS level from the
  previous level's results in input order after a barrier, so neither thread
  timing nor completion order can influence ids, depths or parents.
* ``set``: URL set + per-URL content fields only. This is what the streaming
  (Mercator) frontier guarantees, and ONLY when neither max_pages nor
  max_depth truncates the crawl: ids follow completion order, and a URL's
  depth/parent are those of whichever discovery reached the coordinator
  first. Two "claim" cases below demonstrate the failure modes when limits
  bind (they PASS when the predicted difference is observed).

Exit status is 1 if any case FAILs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from crawler.common import CrawlResult, UrlEntry, WorkerOversubscriptionWarning, load_urls
from crawler.parallel import crawl_entries_parallel
from crawler.sequential import crawl_entries_sequential
from experiments.compare import EXACT, SET, compare_results, url_set
from experiments.edge_site import EdgeSite
from experiments.synthetic_site import SyntheticSiteProcess, crawl_kwargs_for, get_preset

PARALLEL_WORKERS: tuple[int, ...] = (2, 4, 12)
SCHEDULES: tuple[str, ...] = ("dynamic", "static-chunks", "largest-first")


@dataclass
class CaseResult:
    name: str
    passed: bool
    detail: str
    seconds: float = 0.0
    checks: list[str] = field(default_factory=list)


def _par(entries: Sequence[UrlEntry], p: int, **kw: Any) -> list[CrawlResult]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WorkerOversubscriptionWarning)
        return crawl_entries_parallel(list(entries), max_workers=p, **kw)


def _seq(entries: Sequence[UrlEntry], **kw: Any) -> list[CrawlResult]:
    return crawl_entries_sequential(list(entries), **kw)


def _equivalence_checks(
    entries: Sequence[UrlEntry],
    kw: dict[str, Any],
    *,
    workers: Sequence[int] = PARALLEL_WORKERS,
    schedules: Sequence[str] = SCHEDULES,
    streaming: bool = True,
    streaming_per_host: int = 4,
) -> tuple[bool, list[str], int]:
    """Run serial once, then every parallel configuration; return (ok, checks, rows)."""
    reference = _seq(entries, **kw)
    checks: list[str] = []
    ok = True
    for p in workers:
        for sched in schedules:
            res = _par(entries, p, frontier_mode="level", schedule=sched, **kw)
            problems = compare_results(reference, res, level=EXACT)
            ok &= not problems
            checks.append(f"level p={p} {sched}: " + ("exact" if not problems else "; ".join(problems)))
        if streaming:
            res = _par(
                entries,
                p,
                frontier_mode="streaming",
                per_host_concurrency=streaming_per_host,
                **kw,
            )
            problems = compare_results(reference, res, level=SET)
            ok &= not problems
            checks.append(f"streaming p={p}: " + ("set-equal" if not problems else "; ".join(problems)))
    return ok, checks, len(reference)


def _edge_kw(**overrides: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "timeout": 5.0,
        "min_delay": 0.0,
        "max_retries": 0,
        "respect_robots": True,
    }
    kw.update(overrides)
    return kw


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def case_empty_input(site: EdgeSite, tmp: Path) -> CaseResult:
    path = tmp / "empty.txt"
    path.write_bytes(b"\xef\xbb\xbf\n   \n\t\n")  # BOM + blank lines
    entries = load_urls(path)
    seq = _seq(entries, **_edge_kw())
    par = _par(entries, 4, **_edge_kw())
    passed = entries == [] and seq == [] and par == []
    return CaseResult("empty input", passed, f"{len(entries)} entries, seq={len(seq)} par={len(par)} rows")


def case_one_url(site: EdgeSite, tmp: Path) -> CaseResult:
    entries = [UrlEntry(id=1, url=site.url("/ok/one"))]
    ok, checks, rows = _equivalence_checks(entries, _edge_kw())
    return CaseResult("one URL", ok and rows == 1, f"{rows} row", checks=checks)


def case_duplicate_urls(site: EdgeSite, tmp: Path) -> CaseResult:
    one, two = site.url("/ok/one"), site.url("/ok/two")
    path = tmp / "dups.txt"
    path.write_text(f"{one}\n{two}\n{one}\n  {two}  \n\n{one}\n", encoding="utf-8")
    entries = load_urls(path)
    dedup_ok = [e.url for e in entries] == [one, two] and [e.id for e in entries] == [1, 2]
    ok, checks, rows = _equivalence_checks(entries, _edge_kw())
    # BFS mode: a link back to an already-visited seed must not be re-crawled.
    ok_bfs, checks_bfs, rows_bfs = _equivalence_checks(entries, _edge_kw(max_depth=3))
    passed = dedup_ok and ok and ok_bfs and rows == 2 and rows_bfs == 2
    return CaseResult(
        "duplicate URLs",
        passed,
        f"input 6 lines -> {len(entries)} unique; bfs rows={rows_bfs}",
        checks=checks + ["[bfs] " + c for c in checks_bfs],
    )


def case_invalid_urls(site: EdgeSite, tmp: Path) -> CaseResult:
    raw = [
        "not-a-url",
        "ftp://example.com/x",
        "http:///missing-host",
        "https://bad host/p",
        "http://example.com:99999/bad-port",
        site.url("/ok/one"),
    ]
    entries = [UrlEntry(id=i + 1, url=u) for i, u in enumerate(raw)]
    ok, checks, rows = _equivalence_checks(entries, _edge_kw())
    ref = _seq(entries, **_edge_kw())
    invalid_ok = all(r.error.startswith("Invalid URL:") for r in ref[:5]) and not ref[5].error
    return CaseResult("invalid URLs", ok and invalid_ok and rows == 6, f"{rows} rows, 5 invalid", checks=checks)


def case_http_errors(site: EdgeSite, tmp: Path) -> CaseResult:
    entries = [
        UrlEntry(id=1, url=site.url("/err/404")),
        UrlEntry(id=2, url=site.url("/err/500")),
        UrlEntry(id=3, url=site.url("/json")),
        UrlEntry(id=4, url=site.url("/private/page")),
        UrlEntry(id=5, url=site.url("/ok/one")),
    ]
    ok, checks, rows = _equivalence_checks(entries, _edge_kw())
    ref = _seq(entries, **_edge_kw())
    statuses = [r.status for r in ref]
    expected = statuses[:2] == [404, 500] and "Non-HTML" in ref[2].error and "robots" in ref[3].error
    return CaseResult(
        "404 / 500 / non-HTML / robots-blocked",
        ok and expected,
        f"statuses={statuses}",
        checks=checks,
    )


def case_timeouts(site: EdgeSite, tmp: Path) -> CaseResult:
    entries = [
        UrlEntry(id=1, url=site.url("/hang")),
        UrlEntry(id=2, url=site.url("/ok/one")),
    ]
    kw = _edge_kw(timeout=0.5)
    ok, checks, rows = _equivalence_checks(entries, kw, workers=(2, 4), schedules=("dynamic",))
    ref = _seq(entries, **kw)
    timed_out = "timed out" in ref[0].error.lower() and ref[0].fetch_duration < 2.0
    return CaseResult("timeouts", ok and timed_out, f"hang row: {ref[0].error!r}", checks=checks)


def case_max_pages_level(site: EdgeSite, tmp: Path) -> CaseResult:
    entries = [UrlEntry(id=1, url=site.url("/h/s"))]
    checks: list[str] = []
    ok = True
    for max_pages in (1, 2, 4, 5):
        kw = _edge_kw(max_depth=5, max_pages=max_pages)
        sub_ok, sub_checks, rows = _equivalence_checks(entries, kw, streaming=False)
        ok &= sub_ok and rows == max_pages
        checks.extend(f"max_pages={max_pages}: {c}" for c in sub_checks)
    return CaseResult("max-pages limit (level BFS, binding)", ok, "rows == max_pages, exact match", checks=checks)


def case_max_depth_level(site: EdgeSite, tmp: Path) -> CaseResult:
    entries = [UrlEntry(id=1, url=site.url("/h/s"))]
    checks: list[str] = []
    ok = True
    expected_rows = {0: 1, 1: 3, 2: 6, 3: 6}
    for depth, want in expected_rows.items():
        sub_ok, sub_checks, rows = _equivalence_checks(entries, _edge_kw(max_depth=depth), streaming=False)
        ok &= sub_ok and rows == want
        checks.extend(f"depth={depth} rows={rows}: {c}" for c in sub_checks)
    return CaseResult("max-depth limit (level BFS)", ok, "rows per depth 1/3/6/6", checks=checks)


def case_streaming_unbounded(site: EdgeSite, tmp: Path) -> CaseResult:
    entries = [UrlEntry(id=1, url=site.url("/g/s"))]
    ok, checks, rows = _equivalence_checks(
        entries, _edge_kw(max_depth=10, max_pages=1000), schedules=("dynamic",)
    )
    return CaseResult(
        "claim: streaming is set-equal when limits do not bind", ok, f"{rows} rows", checks=checks
    )


def case_streaming_max_pages_binding(site: EdgeSite, tmp: Path) -> CaseResult:
    entries = [UrlEntry(id=1, url=site.url("/g/s"))]
    kw = _edge_kw(max_depth=10, max_pages=4)
    level = _seq(entries, **kw)
    stream = _par(entries, 4, frontier_mode="streaming", per_host_concurrency=4, **kw)
    lv, st = url_set(level), url_set(stream)
    differs = lv != st and len(lv) == len(st) == 4
    detail = (
        f"level={sorted(u.rsplit('/', 1)[-1] for u in lv)} "
        f"streaming={sorted(u.rsplit('/', 1)[-1] for u in st)}"
    )
    return CaseResult("claim: streaming URL set differs when max-pages binds", differs, detail)


def case_streaming_depth_differs(site: EdgeSite, tmp: Path) -> CaseResult:
    entries = [UrlEntry(id=1, url=site.url("/g/s"))]
    kw = _edge_kw(max_depth=10, max_pages=1000)
    level = {r.url: r for r in _seq(entries, **kw)}
    stream = {r.url: r for r in _par(entries, 4, frontier_mode="streaming", per_host_concurrency=4, **kw)}
    x = site.url("/g/x")
    same_set = set(level) == set(stream)
    claim = (
        same_set
        and level[x].depth == 2
        and stream[x].depth == 3
        and level[x].parent_url.endswith("/g/a")
        and stream[x].parent_url.endswith("/g/c")
    )
    detail = (
        f"x: level depth={level[x].depth} parent={level[x].parent_url.rsplit('/', 1)[-1]}; "
        f"streaming depth={stream[x].depth} parent={stream[x].parent_url.rsplit('/', 1)[-1]}"
    )
    return CaseResult("claim: streaming depth/parent can differ (same URL set)", claim, detail)


EDGE_CASES: tuple[Callable[[EdgeSite, Path], CaseResult], ...] = (
    case_empty_input,
    case_one_url,
    case_duplicate_urls,
    case_invalid_urls,
    case_http_errors,
    case_timeouts,
    case_max_pages_level,
    case_max_depth_level,
    case_streaming_unbounded,
    case_streaming_max_pages_binding,
    case_streaming_depth_differs,
)


def case_synthetic_site(size: str, *, workers: Sequence[int] = PARALLEL_WORKERS) -> CaseResult:
    spec = get_preset(size)
    with SyntheticSiteProcess(spec) as site:
        entries = [UrlEntry(id=i + 1, url=u) for i, u in enumerate(site.seed_urls())]
        kw = crawl_kwargs_for(spec)
        ok, checks, rows = _equivalence_checks(
            entries,
            kw,
            workers=workers,
            schedules=("dynamic",) if size == "large" else SCHEDULES,
            streaming_per_host=max(2, -(-max(workers) // spec.effective_hosts)),
        )
        expected = len(site.plan.reachable_ids())
    return CaseResult(
        f"synthetic site '{size}' ({spec.n_pages} pages)",
        ok and rows == expected,
        f"{rows} rows (plan predicts {expected})",
        checks=checks,
    )


def run_all(sizes: Sequence[str], *, quick: bool, verbose: bool) -> list[CaseResult]:
    import tempfile

    results: list[CaseResult] = []
    with tempfile.TemporaryDirectory() as td, EdgeSite() as site:
        tmp = Path(td)
        for case in EDGE_CASES:
            t0 = time.perf_counter()
            res = case(site, tmp)
            res.seconds = time.perf_counter() - t0
            _print_case(res, verbose)
            results.append(res)
    for size in (["tiny"] if quick else sizes):
        t0 = time.perf_counter()
        res = case_synthetic_site(size, workers=(2, 4) if quick else PARALLEL_WORKERS)
        res.seconds = time.perf_counter() - t0
        _print_case(res, verbose)
        results.append(res)
    return results


def _print_case(res: CaseResult, verbose: bool) -> None:
    status = "PASS" if res.passed else "FAIL"
    print(f"{status}  {res.name:<58} {res.detail}  [{res.seconds:.1f}s]", flush=True)
    if verbose or not res.passed:
        for check in res.checks:
            print(f"        - {check}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serial vs parallel output verification.")
    parser.add_argument("--sizes", nargs="+", default=["small", "large"], help="Synthetic presets to verify.")
    parser.add_argument("--quick", action="store_true", help="Boundary cases + tiny site only.")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print every sub-check.")
    parser.add_argument("--report", default=None, help="Write a JSON report to this path.")
    args = parser.parse_args(argv)

    results = run_all(args.sizes, quick=args.quick, verbose=args.verbose)
    failed = [r for r in results if not r.passed]
    print(f"\n{len(results) - len(failed)}/{len(results)} cases passed")
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
