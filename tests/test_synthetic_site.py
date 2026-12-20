"""Offline tests for the seeded synthetic site generator and its keep-alive server."""

from __future__ import annotations

import difflib
import http.client
import json
import time
from urllib.parse import urlsplit

import pytest

from crawler.common import UrlEntry, extract_full_page_data
from crawler.sequential import crawl_entries_sequential
from experiments.synthetic_site import (
    KIND_DUPLICATE,
    KIND_DYNAMIC,
    KIND_ERROR,
    KIND_HANG,
    KIND_NEAR_DUPLICATE,
    PRESETS,
    SiteSpec,
    SizeClass,
    SyntheticSite,
    SyntheticSiteProcess,
    build_plan,
    crawl_kwargs_for,
    get_preset,
)

FAST = dict(latency_ms=0.0, latency_jitter_ms=0.0, bandwidth_bytes_per_s=0.0, slow_extra_ms=0.0)
SMALL_MIX = (
    SizeClass("small", 0.8, 1_000, 2_000),
    SizeClass("medium", 0.15, 10_000, 12_000),
    SizeClass("large", 0.05, 40_000, 50_000),
)


def _spec(**kw: object) -> SiteSpec:
    base = dict(n_pages=120, n_hosts=4, size_mix=SMALL_MIX, **FAST)
    base.update(kw)
    return SiteSpec(**base)  # type: ignore[arg-type]


def test_plan_is_deterministic_and_seed_sensitive() -> None:
    a, b = build_plan(_spec()), build_plan(_spec())
    assert a.pages == b.pages and a.missing_ids == b.missing_ids
    c = build_plan(_spec(seed=7))
    assert [p.links for p in c.pages] != [p.links for p in a.pages]
    assert _spec().fingerprint() == _spec().fingerprint() != _spec(seed=7).fingerprint()


def test_size_mix_quotas_are_exact() -> None:
    plan = build_plan(_spec(n_pages=200))
    assert plan.size_class_counts() == {"small": 160, "medium": 30, "large": 10}
    for page in plan.pages:
        cls = next(c for c in SMALL_MIX if c.name == page.size_class)
        assert cls.min_bytes <= page.target_bytes <= cls.max_bytes


def test_special_kinds_only_on_leaves_and_all_pages_reachable() -> None:
    spec = _spec(n_pages=300, error_fraction=0.05, hang_fraction=0.02, dynamic_fraction=0.05)
    plan = build_plan(spec)
    parents = {p.tree_parent for p in plan.pages}
    counts = plan.kind_counts()
    assert counts[KIND_ERROR] == 15 and counts[KIND_HANG] == 6 and counts[KIND_DYNAMIC] == 15
    assert counts[KIND_DUPLICATE] == 9 and counts[KIND_NEAR_DUPLICATE] == 9
    for page in plan.pages:
        if page.kind != "normal":
            assert page.id not in parents, "special pages must be leaves"
            assert page.id >= plan.n_hosts, "seeds are never special"
    reachable = plan.reachable_ids()
    assert set(range(spec.n_pages)) <= reachable


@pytest.mark.parametrize("dist", ["fixed", "poisson", "geometric", "zipf"])
def test_out_degree_distributions(dist: str) -> None:
    plan = build_plan(_spec(n_pages=400, out_degree_dist=dist, out_degree_mean=5.0, dead_link_fraction=0.0))
    extra = [
        len(p.links) - sum(1 for q in plan.pages if q.tree_parent == p.id)
        for p in plan.pages
        if p.kind not in (KIND_ERROR, KIND_HANG, KIND_DUPLICATE, KIND_NEAR_DUPLICATE)
    ]
    mean = sum(extra) / len(extra)
    assert 2.0 < mean < 8.0, (dist, mean)
    if dist == "fixed":
        assert max(extra) <= 5


def test_content_kinds_and_keepalive_server() -> None:
    spec = _spec(n_pages=80, dynamic_fraction=0.1, duplicate_fraction=0.05, near_duplicate_fraction=0.05)
    with SyntheticSite(spec) as site:
        plan = site.plan
        assert site.content is not None
        bodies = site.content.bodies

        dyn = next(p for p in plan.pages if p.kind == KIND_DYNAMIC)
        data = extract_full_page_data(bodies[dyn.id], base_url=site.url_of(dyn.id))
        assert data.page_type == "dynamic_suspected" and data.has_embedded_state
        assert b'<div id="__next"></div>' in bodies[dyn.id] and b"__NEXT_DATA__" in bodies[dyn.id]

        dup = next(p for p in plan.pages if p.kind == KIND_DUPLICATE)
        dup_data = extract_full_page_data(bodies[dup.id], base_url=site.url_of(dup.id))
        src_data = extract_full_page_data(bodies[dup.source_id], base_url=site.url_of(dup.source_id))
        # Same text, hash, title and *resolved* link targets; hrefs may be
        # written relative on one host and absolute on the other.
        assert dup_data.text == src_data.text and dup_data.content_hash == src_data.content_hash
        assert dup_data.title == src_data.title
        assert [l["url"] for l in dup_data.links] == [l["url"] for l in src_data.links]
        assert dup_data.canonical_url == site.url_of(dup.source_id)

        near = next(p for p in plan.pages if p.kind == KIND_NEAR_DUPLICATE)
        src_text = extract_full_page_data(bodies[near.source_id]).text.split()
        near_text = extract_full_page_data(bodies[near.id]).text.split()
        same = difflib.SequenceMatcher(None, src_text, near_text, autojunk=False).ratio()
        assert 0.85 < same < 1.0, same  # ~5% of words mutated

        # Keep-alive: several requests over ONE TCP connection.
        host = urlsplit(site.host_urls[0])
        before = site.content.connections_opened
        conn = http.client.HTTPConnection(host.hostname, host.port, timeout=5)
        try:
            for pid in (0, plan.n_hosts, 2 * plan.n_hosts):
                conn.request("GET", f"/p/{pid}")
                resp = conn.getresponse()
                assert resp.status == 200
                assert resp.read() == bodies[pid]
            conn.request("GET", "/p/1")  # page 1 lives on host 1, not host 0
            resp = conn.getresponse()
            assert resp.status == 404
            resp.read()
        finally:
            conn.close()
        assert site.content.connections_opened - before == 1

        api = site.content.api_bodies[dyn.id]
        assert json.loads(api)["id"] == dyn.id


def test_latency_and_bandwidth_throttle() -> None:
    spec = _spec(
        n_pages=8,
        n_hosts=1,
        size_mix=(SizeClass("only", 1.0, 200_000, 200_000),),
        latency_ms=100.0,
        bandwidth_bytes_per_s=1_000_000.0,
    )
    with SyntheticSite(spec) as site:
        host = urlsplit(site.host_urls[0])
        conn = http.client.HTTPConnection(host.hostname, host.port, timeout=10)
        t0 = time.perf_counter()
        conn.request("GET", "/p/0")
        body = conn.getresponse().read()
        elapsed = time.perf_counter() - t0
        conn.close()
    # 0.1 s latency + ~0.2 s transfer at 1 MB/s for ~200 KB.
    assert len(body) >= 200_000
    assert 0.25 <= elapsed < 2.0, elapsed


def test_crawl_sees_every_reachable_page_and_error_kinds() -> None:
    spec = _spec(n_pages=60, error_fraction=0.05, dead_link_fraction=0.2)
    with SyntheticSite(spec) as site:
        entries = [UrlEntry(id=i + 1, url=u) for i, u in enumerate(site.seed_urls())]
        results = crawl_entries_sequential(entries, **crawl_kwargs_for(spec))
        plan = site.plan
    assert len(results) == len(plan.reachable_ids())
    by_status: dict[object, int] = {}
    for r in results:
        by_status[r.status] = by_status.get(r.status, 0) + 1
    assert by_status.get(500) == plan.kind_counts()[KIND_ERROR]
    assert by_status.get(404, 0) == sum(1 for m in plan.missing_ids if m in plan.reachable_ids())


def test_hang_pages_time_out() -> None:
    spec = _spec(n_pages=40, hang_fraction=0.05, hang_ms=2_000.0)
    with SyntheticSite(spec) as site:
        hang = next(p for p in site.plan.pages if p.kind == KIND_HANG)
        res = crawl_entries_sequential([UrlEntry(id=1, url=site.url_of(hang.id))], timeout=0.3, min_delay=0.0)
    assert "timed out" in res[0].error.lower()


def test_site_process_serves_same_content_out_of_process() -> None:
    spec = PRESETS["tiny"]
    with SyntheticSiteProcess(spec) as site:
        assert len(site.host_urls) == spec.effective_hosts
        assert site.info["n_pages"] == spec.n_pages
        entries = [UrlEntry(id=i + 1, url=u) for i, u in enumerate(site.seed_urls())]
        results = crawl_entries_sequential(entries, **crawl_kwargs_for(spec))
        assert len(results) == len(site.plan.reachable_ids())
        proc = site.proc
    assert proc is not None and proc.poll() is not None, "server process must exit on stop()"


def test_presets_and_validation() -> None:
    assert {"tiny", "small", "medium", "large"} <= set(PRESETS)
    assert PRESETS["small"].n_pages < PRESETS["medium"].n_pages < PRESETS["large"].n_pages
    assert get_preset("small", n_pages=5).n_pages == 5
    with pytest.raises(KeyError):
        get_preset("huge")
    with pytest.raises(ValueError):
        SiteSpec(n_pages=10, size_mix=(SizeClass("a", 0.5, 1, 2),))
    with pytest.raises(ValueError):
        SiteSpec(n_pages=10, out_degree_dist="bogus")
    roundtrip = SiteSpec.from_dict(PRESETS["large"].to_dict())
    assert roundtrip == PRESETS["large"]
