"""Deterministic, seeded synthetic multi-host website for reproducible crawl benchmarks.

Model (maps onto the A2 cost model T_serial ~ sum(L_i + P_i)):
- L_i (network wait) is controlled per page by ``latency_ms`` (+ seeded jitter,
  + ``slow_extra_ms`` for slow pages) and by a per-connection bandwidth cap.
- P_i (local CPU work) is controlled by the page-size mix: parse cost grows
  roughly linearly with HTML size.

The site is a set of ``n_hosts`` origins (one loopback port each). Page ``i``
lives on host ``i % n_hosts``; pages ``0..n_hosts-1`` are the seeds (one per
host, so ``--same-domain`` keeps every host in scope). A spanning tree
(``parent(i) = (i - H) // branching``) guarantees every page is reachable by
BFS from the seeds; extra out-links are drawn from a configurable out-degree
distribution, half uniformly and half preferentially (power-law hub weights),
so the link graph has the skewed in-degree PageRank is interesting on.

Special pages (errors, hangs, dynamic/SPA, exact and near duplicates) are only
placed on tree *leaves*, so they can never disconnect the reachable set.

Everything is a pure function of (SiteSpec, seed): the page plan is computed
without generating content, and each page's content uses its own RNG stream
``default_rng([seed, page_id])``, so generation order does not matter.

Run as a separate process (recommended for timing, so server threads do not
compete with the crawler for the GIL)::

    py -3.14 -m experiments.synthetic_site serve --preset small

which prints one JSON line ``{"ready": true, "hosts": [...], ...}`` on stdout
and serves until stdin is closed or the process is terminated.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import numpy as np

KIND_NORMAL = "normal"
KIND_DYNAMIC = "dynamic"
KIND_DUPLICATE = "duplicate"
KIND_NEAR_DUPLICATE = "near_duplicate"
KIND_ERROR = "error"
KIND_HANG = "hang"
SPECIAL_LEAF_KINDS: tuple[str, ...] = (
    KIND_ERROR,
    KIND_HANG,
    KIND_DYNAMIC,
    KIND_DUPLICATE,
    KIND_NEAR_DUPLICATE,
)
OUT_DEGREE_DISTRIBUTIONS: tuple[str, ...] = ("fixed", "poisson", "geometric", "zipf")
HOST_PLACEHOLDER = "@@H{}@@"
_VOCAB_SIZE = 6000
_ZIPF_S = 1.07


@dataclass(frozen=True)
class SizeClass:
    """A page-size class: ``fraction`` of pages get a target size in [min, max] bytes."""

    name: str
    fraction: float
    min_bytes: int
    max_bytes: int


DEFAULT_SIZE_MIX: tuple[SizeClass, ...] = (
    SizeClass("small", 0.80, 4_000, 6_000),
    SizeClass("medium", 0.15, 180_000, 220_000),
    SizeClass("large", 0.05, 2_000_000, 3_000_000),
)


@dataclass(frozen=True)
class SiteSpec:
    """All knobs of the synthetic site. Equal specs always yield identical sites."""

    n_pages: int
    seed: int = 440
    n_hosts: int = 8
    tree_branching: int = 4
    out_degree_dist: str = "geometric"
    out_degree_mean: float = 6.0
    preferential_fraction: float = 0.5
    size_mix: tuple[SizeClass, ...] = DEFAULT_SIZE_MIX
    latency_ms: float = 40.0
    latency_jitter_ms: float = 10.0
    bandwidth_bytes_per_s: float = 20_000_000.0  # per connection; 0 = unlimited
    dynamic_fraction: float = 0.05
    duplicate_fraction: float = 0.03
    near_duplicate_fraction: float = 0.03
    near_duplicate_mutation: float = 0.05
    slow_fraction: float = 0.02
    slow_extra_ms: float = 400.0
    error_fraction: float = 0.02
    hang_fraction: float = 0.0
    hang_ms: float = 5_000.0
    dead_link_fraction: float = 0.05  # pages carrying one unique dead (404) link

    def __post_init__(self) -> None:
        if self.n_pages < 0:
            raise ValueError("n_pages must be >= 0")
        if self.n_hosts < 1:
            raise ValueError("n_hosts must be >= 1")
        if self.tree_branching < 1:
            raise ValueError("tree_branching must be >= 1")
        if self.out_degree_dist not in OUT_DEGREE_DISTRIBUTIONS:
            raise ValueError(
                f"out_degree_dist must be one of {OUT_DEGREE_DISTRIBUTIONS}"
            )
        if self.size_mix and abs(sum(c.fraction for c in self.size_mix) - 1.0) > 1e-6:
            raise ValueError("size_mix fractions must sum to 1")
        for name in (
            "dynamic_fraction",
            "duplicate_fraction",
            "near_duplicate_fraction",
            "slow_fraction",
            "error_fraction",
            "hang_fraction",
            "dead_link_fraction",
            "preferential_fraction",
        ):
            val = getattr(self, name)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")

    @property
    def effective_hosts(self) -> int:
        return max(1, min(self.n_hosts, self.n_pages)) if self.n_pages else self.n_hosts

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["size_mix"] = [dataclasses.asdict(c) for c in self.size_mix]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SiteSpec:
        data = dict(data)
        if "size_mix" in data:
            data["size_mix"] = tuple(SizeClass(**c) for c in data["size_mix"])
        return cls(**data)

    def fingerprint(self) -> str:
        """Stable short hash of the spec (recorded with every benchmark row)."""
        blob = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:12]

    def replace(self, **changes: Any) -> SiteSpec:
        return dataclasses.replace(self, **changes)


# Presets. Page counts were calibrated on the reference machine (i5-1245U,
# CPython 3.14.7 GIL build) so the *serial* crawl lands in the target window;
# see docs/EXPERIMENT_LOG.md for the calibration runs.
PRESETS: dict[str, SiteSpec] = {
    "tiny": SiteSpec(n_pages=40, n_hosts=4, latency_ms=5.0, latency_jitter_ms=2.0,
                     size_mix=(SizeClass("small", 0.9, 2_000, 4_000),
                               SizeClass("medium", 0.1, 20_000, 30_000)),
                     slow_extra_ms=50.0),
    "small": SiteSpec(n_pages=40),
    "medium": SiteSpec(n_pages=220),
    "large": SiteSpec(n_pages=640),
}


def get_preset(name: str, **overrides: Any) -> SiteSpec:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    spec = PRESETS[name]
    return spec.replace(**overrides) if overrides else spec


# ---------------------------------------------------------------------------
# Page plan (cheap: no content generation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PagePlan:
    id: int
    host: int
    kind: str
    size_class: str
    target_bytes: int
    latency_ms: float
    slow: bool
    links: tuple[int, ...]  # page ids; ids >= n_pages are "missing" (404) targets
    tree_parent: int  # -1 for seeds
    source_id: int = -1  # for duplicate / near_duplicate pages

    @property
    def status(self) -> int:
        if self.kind == KIND_ERROR:
            return 500
        return 200


@dataclass
class SitePlan:
    spec: SiteSpec
    pages: list[PagePlan]
    missing_ids: tuple[int, ...]

    @property
    def n_hosts(self) -> int:
        return self.spec.effective_hosts

    def seed_ids(self) -> list[int]:
        return list(range(min(self.n_hosts, len(self.pages))))

    def host_of(self, page_id: int) -> int:
        return page_id % self.n_hosts

    def path_of(self, page_id: int) -> str:
        return f"/p/{page_id}"

    def kind_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for page in self.pages:
            counts[page.kind] = counts.get(page.kind, 0) + 1
        return counts

    def size_class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for page in self.pages:
            counts[page.size_class] = counts.get(page.size_class, 0) + 1
        return counts

    def reachable_ids(self) -> set[int]:
        """Ids (including missing 404 targets) reachable by following <a> links.

        Mirrors what the crawler can see: error/hang pages yield no links and
        dynamic pages expose links only inside JSON (not as <a> tags).
        """
        seen: set[int] = set(self.seed_ids())
        stack = list(seen)
        n = len(self.pages)
        while stack:
            pid = stack.pop()
            if pid >= n:
                continue
            page = self.pages[pid]
            if page.kind in (KIND_ERROR, KIND_HANG, KIND_DYNAMIC):
                continue
            for target in page.links:
                if target not in seen:
                    seen.add(target)
                    stack.append(target)
        return seen


def _quota_counts(total: int, fractions: Sequence[float]) -> list[int]:
    """Largest-remainder apportionment so class counts sum exactly to ``total``."""
    raw = [total * f for f in fractions]
    counts = [int(math.floor(x)) for x in raw]
    remainder = total - sum(counts)
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - counts[i]), i))
    for i in order[:remainder]:
        counts[i] += 1
    return counts


def _draw_out_degree(rng: np.random.Generator, spec: SiteSpec) -> int:
    mean = spec.out_degree_mean
    if mean <= 0:
        return 0
    if spec.out_degree_dist == "fixed":
        return int(round(mean))
    if spec.out_degree_dist == "poisson":
        return int(rng.poisson(mean))
    if spec.out_degree_dist == "geometric":
        # Support {0,1,2,...} with the requested mean.
        p = 1.0 / (1.0 + mean)
        return int(rng.geometric(p) - 1)
    # zipf: heavy tail, rescaled so the mean is roughly ``mean``; capped.
    return int(min(rng.zipf(2.2) * mean / 2.5, 50 * mean))


def build_plan(spec: SiteSpec) -> SitePlan:
    """Compute the deterministic page plan (kinds, sizes, latency, link graph)."""
    n = spec.n_pages
    hosts = spec.effective_hosts
    rng = np.random.default_rng([spec.seed, 0xC5C440])

    # Size classes: exact quotas, deterministically shuffled over all pages.
    classes = list(spec.size_mix)
    counts = _quota_counts(n, [c.fraction for c in classes])
    class_of: list[SizeClass] = []
    for cls, count in zip(classes, counts):
        class_of.extend([cls] * count)
    perm = rng.permutation(n) if n else np.array([], dtype=np.int64)
    page_class: list[SizeClass] = [class_of[0]] * n if n else []
    for slot, pid in enumerate(perm.tolist()):
        page_class[pid] = class_of[slot]

    # Spanning tree over seeds 0..H-1.
    k = spec.tree_branching
    tree_parent = [-1] * n
    has_child = [False] * n
    for i in range(hosts, n):
        parent = (i - hosts) // k
        tree_parent[i] = parent
        has_child[parent] = True

    # Special kinds only on leaves (never seeds, never tree-internal nodes).
    leaves = [i for i in range(hosts, n) if not has_child[i]]
    leaves_perm = [leaves[j] for j in rng.permutation(len(leaves)).tolist()]
    kind = [KIND_NORMAL] * n
    special_quota = {
        KIND_ERROR: int(round(n * spec.error_fraction)),
        KIND_HANG: int(round(n * spec.hang_fraction)),
        KIND_DYNAMIC: int(round(n * spec.dynamic_fraction)),
        KIND_DUPLICATE: int(round(n * spec.duplicate_fraction)),
        KIND_NEAR_DUPLICATE: int(round(n * spec.near_duplicate_fraction)),
    }
    cursor = 0
    large_names = {classes[-1].name} if len(classes) > 1 else set()
    for special in SPECIAL_LEAF_KINDS:
        need = special_quota[special]
        while need > 0 and cursor < len(leaves_perm):
            pid = leaves_perm[cursor]
            cursor += 1
            if special == KIND_DYNAMIC and page_class[pid].name in large_names:
                # SPA shells with multi-MB JSON are unrealistic; skip this leaf.
                continue
            kind[pid] = special
            need -= 1

    # Duplicate sources: a NORMAL page of the same size class (fallback: any normal).
    normal_by_class: dict[str, list[int]] = {}
    for pid in range(n):
        if kind[pid] == KIND_NORMAL:
            normal_by_class.setdefault(page_class[pid].name, []).append(pid)
    all_normal = [pid for pid in range(n) if kind[pid] == KIND_NORMAL]
    source_of = [-1] * n
    for pid in range(n):
        if kind[pid] in (KIND_DUPLICATE, KIND_NEAR_DUPLICATE):
            pool = normal_by_class.get(page_class[pid].name) or all_normal
            if pool:
                source_of[pid] = pool[int(rng.integers(len(pool)))]
            else:
                kind[pid] = KIND_NORMAL

    # Slow flag: independent of kind, never on seeds.
    slow = [False] * n
    n_slow = int(round(n * spec.slow_fraction))
    candidates = list(range(hosts, n))
    if candidates and n_slow:
        for pid in rng.permutation(candidates)[:n_slow].tolist():
            slow[pid] = True

    # Out-links: tree children + random targets (uniform / preferential) + missing.
    children: list[list[int]] = [[] for _ in range(n)]
    for i in range(hosts, n):
        children[tree_parent[i]].append(i)
    if n:
        pref_w = 1.0 / np.power(np.arange(1, n + 1, dtype=np.float64), 0.8)
        pref_w /= pref_w.sum()
    missing_ids: list[int] = []
    links: list[tuple[int, ...]] = []
    for pid in range(n):
        out: list[int] = list(children[pid])
        if kind[pid] not in (KIND_ERROR, KIND_HANG):
            degree = _draw_out_degree(rng, spec)
            if degree and n > 1:
                n_pref = int(rng.binomial(degree, spec.preferential_fraction))
                targets = []
                if n_pref:
                    targets.extend(rng.choice(n, size=n_pref, p=pref_w).tolist())
                if degree - n_pref:
                    targets.extend(rng.integers(0, n, size=degree - n_pref).tolist())
                out.extend(t for t in targets if t != pid)
            if spec.dead_link_fraction and rng.random() < spec.dead_link_fraction:
                # Each dead id is unique, so it yields exactly one 404 row.
                mid = n + len(missing_ids)
                missing_ids.append(mid)
                out.append(mid)
        links.append(tuple(out))

    jitter = rng.uniform(-spec.latency_jitter_ms, spec.latency_jitter_ms, size=n) if n else []
    size_draw = rng.random(n) if n else []

    pages: list[PagePlan] = []
    for pid in range(n):
        cls = page_class[pid]
        target = int(cls.min_bytes + (cls.max_bytes - cls.min_bytes) * float(size_draw[pid]))
        lat = max(0.0, spec.latency_ms + float(jitter[pid]))
        if slow[pid]:
            lat += spec.slow_extra_ms
        src = source_of[pid]
        # Duplicates mirror their source's links so they are real copies
        # (they are leaves, so no tree child is lost).
        is_copy = kind[pid] in (KIND_DUPLICATE, KIND_NEAR_DUPLICATE) and src >= 0
        page_links = links[src] if is_copy else links[pid]
        pages.append(
            PagePlan(
                id=pid,
                host=pid % hosts,
                kind=kind[pid],
                size_class=cls.name,
                target_bytes=target,
                latency_ms=round(lat, 3),
                slow=slow[pid],
                links=tuple(page_links),
                tree_parent=tree_parent[pid],
                source_id=src,
            )
        )
    return SitePlan(spec=spec, pages=pages, missing_ids=tuple(missing_ids))


# ---------------------------------------------------------------------------
# Content generation
# ---------------------------------------------------------------------------


class _Vocabulary:
    """Deterministic pseudo-word vocabulary with Zipfian frequencies."""

    def __init__(self, seed: int) -> None:
        rng = np.random.default_rng([seed, 0xF00D])
        consonants = list("bcdfghjklmnprstvwz")
        vowels = list("aeiou")
        words: list[str] = []
        seen: set[str] = set()
        while len(words) < _VOCAB_SIZE:
            n_syl = int(rng.integers(1, 4))
            word = "".join(
                consonants[int(rng.integers(len(consonants)))]
                + vowels[int(rng.integers(len(vowels)))]
                + (consonants[int(rng.integers(len(consonants)))] if rng.random() < 0.3 else "")
                for _ in range(n_syl)
            )
            if word not in seen:
                seen.add(word)
                words.append(word)
        self.words = words
        ranks = np.arange(1, _VOCAB_SIZE + 1, dtype=np.float64)
        probs = 1.0 / np.power(ranks, _ZIPF_S)
        self.cdf = np.cumsum(probs / probs.sum())

    def sample(self, rng: np.random.Generator, count: int) -> list[str]:
        idx = np.searchsorted(self.cdf, rng.random(count), side="right")
        np.minimum(idx, _VOCAB_SIZE - 1, out=idx)
        words = self.words
        return [words[i] for i in idx.tolist()]


def _paragraphs_for(vocab: _Vocabulary, rng: np.random.Generator, target_bytes: int) -> list[str]:
    """Generate paragraphs whose total length approximates ``target_bytes``."""
    paragraphs: list[str] = []
    total = 0
    # ~7.2 bytes per word incl. space for this vocabulary.
    while total < target_bytes:
        n_words = int(rng.integers(60, 121))
        text = " ".join(vocab.sample(rng, n_words))
        paragraphs.append(text)
        total += len(text) + 7
    return paragraphs


def _mutate_paragraphs(
    paragraphs: list[str], vocab: _Vocabulary, rng: np.random.Generator, rate: float
) -> list[str]:
    out: list[str] = []
    for para in paragraphs:
        words = para.split(" ")
        n_mut = int(rng.binomial(len(words), rate))
        if n_mut:
            positions = rng.integers(0, len(words), size=n_mut).tolist()
            replacements = vocab.sample(rng, n_mut)
            for pos, rep in zip(positions, replacements):
                words[pos] = rep
        out.append(" ".join(words))
    return out


def _href(plan: SitePlan, from_host: int, target: int) -> str:
    host = target % plan.n_hosts
    path = plan.path_of(target)
    if host == from_host:
        return path
    return HOST_PLACEHOLDER.format(host) + path


def _canonical_href(plan: SitePlan, page: PagePlan) -> str:
    # An exact mirror declares the original as canonical (as real mirrors do);
    # every other page is its own canonical.
    if page.kind == KIND_DUPLICATE and page.source_id >= 0:
        src = page.source_id
        return HOST_PLACEHOLDER.format(src % plan.n_hosts) + plan.path_of(src)
    return plan.path_of(page.id)


@dataclass
class _PageText:
    title: str
    description: str
    h1: str
    paragraphs: list[str]
    headings: list[tuple[int, str]]  # (paragraph index, "h2"/"h3" text marker)
    images: list[tuple[str, str]]


def _base_text(plan: SitePlan, page: PagePlan, vocab: _Vocabulary) -> _PageText:
    rng = np.random.default_rng([plan.spec.seed, page.id])
    topic = " ".join(vocab.sample(rng, 3)).title()
    paragraphs = _paragraphs_for(vocab, rng, page.target_bytes)
    headings: list[tuple[int, str]] = []
    for idx in range(0, len(paragraphs), 8):
        level = "h2" if (idx // 8) % 3 != 2 else "h3"
        headings.append((idx, level + ":" + " ".join(vocab.sample(rng, 4)).title()))
    images = [
        (f"/img/{page.id}-{k}.png", " ".join(vocab.sample(rng, 2)))
        for k in range(int(rng.integers(0, 4)))
    ]
    return _PageText(
        title=f"Page {page.id} {topic}",
        description=" ".join(vocab.sample(rng, 12)),
        h1=topic,
        paragraphs=paragraphs,
        headings=headings,
        images=images,
    )


def _page_text(plan: SitePlan, page: PagePlan, vocab: _Vocabulary) -> _PageText:
    if page.kind in (KIND_DUPLICATE, KIND_NEAR_DUPLICATE) and page.source_id >= 0:
        src = plan.pages[page.source_id]
        base = _base_text(plan, src, vocab)
        if page.kind == KIND_NEAR_DUPLICATE:
            rng = np.random.default_rng([plan.spec.seed, page.id, 7])
            base.paragraphs = _mutate_paragraphs(
                base.paragraphs, vocab, rng, plan.spec.near_duplicate_mutation
            )
            base.title = base.title + " (revised)"
        return base
    return _base_text(plan, page, vocab)


def render_page_template(plan: SitePlan, page: PagePlan, vocab: _Vocabulary) -> bytes:
    """Render a page's HTML with host placeholders for cross-host links."""
    if page.kind == KIND_ERROR:
        return b"<html><head><title>500 Internal Server Error</title></head><body>error</body></html>"
    text = _page_text(plan, page, vocab)
    if page.kind == KIND_DYNAMIC:
        payload = {
            "props": {
                "pageProps": {
                    "title": text.h1,
                    "summary": text.description,
                    "paragraphs": text.paragraphs,
                    "related": [
                        {"href": _href(plan, page.host, t), "label": f"Page {t}"}
                        for t in page.links
                    ],
                }
            },
            "page": "/p/[id]",
            "buildId": "synthetic",
            "apiEndpoint": f"/api/page/{page.id}.json",
        }
        body = (
            "<!doctype html><html lang=\"en\"><head>"
            f"<title>{text.title}</title>"
            f"<meta name=\"description\" content=\"{text.description}\">"
            "</head><body><div id=\"__next\"></div>"
            "<script id=\"__NEXT_DATA__\" type=\"application/json\">"
            + json.dumps(payload, separators=(",", ":"))
            + "</script><script src=\"/static/app.js\"></script></body></html>"
        )
        return body.encode("utf-8")

    parts: list[str] = [
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">",
        f"<title>{text.title}</title>",
        f"<meta name=\"description\" content=\"{text.description}\">",
        f"<link rel=\"canonical\" href=\"{_canonical_href(plan, page)}\">",
        "</head><body><header><nav><ul>",
    ]
    for target in page.links:
        parts.append(f"<li><a href=\"{_href(plan, page.host, target)}\">Page {target}</a></li>")
    if page.id % 10 == 3:
        parts.append(f"<li><a href=\"/files/report-{page.id}.pdf\">Report PDF</a></li>")
    parts.append("</ul></nav></header><main>")
    parts.append(f"<h1>{text.h1}</h1>")
    heading_at = dict(text.headings)
    for idx, para in enumerate(text.paragraphs):
        marker = heading_at.get(idx)
        if marker is not None:
            level, htext = marker.split(":", 1)
            parts.append(f"<{level}>{htext}</{level}>")
        parts.append(f"<p>{para}</p>")
    for src, alt in text.images:
        parts.append(f"<img src=\"{src}\" alt=\"{alt}\">")
    parts.append("</main><script>window.analytics=1;</script></body></html>")
    return "".join(parts).encode("utf-8")


def render_api_json(plan: SitePlan, page: PagePlan, vocab: _Vocabulary) -> bytes:
    """JSON API payload for a dynamic page (used by the Phase 5 cheap path)."""
    text = _page_text(plan, page, vocab)
    payload = {
        "id": page.id,
        "title": text.h1,
        "summary": text.description,
        "paragraphs": text.paragraphs,
        "related": [f"/p/{t}" for t in page.links],
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# HTTP serving
# ---------------------------------------------------------------------------


@dataclass
class SiteContent:
    """Rendered page bodies with real host URLs substituted in."""

    plan: SitePlan
    host_urls: list[str]
    bodies: list[bytes]
    api_bodies: dict[int, bytes]
    stats_lock: threading.Lock = field(default_factory=threading.Lock)
    requests_served: int = 0
    connections_opened: int = 0

    @classmethod
    def build(cls, plan: SitePlan, host_urls: list[str]) -> SiteContent:
        vocab = _Vocabulary(plan.spec.seed)
        bodies: list[bytes] = []
        api_bodies: dict[int, bytes] = {}
        placeholders = [
            (HOST_PLACEHOLDER.format(h).encode("ascii"), host_urls[h].encode("ascii"))
            for h in range(plan.n_hosts)
        ]
        for page in plan.pages:
            body = render_page_template(plan, page, vocab)
            if b"@@H" in body:
                for marker, url in placeholders:
                    body = body.replace(marker, url)
            bodies.append(body)
            if page.kind == KIND_DYNAMIC:
                api_bodies[page.id] = render_api_json(plan, page, vocab)
        return cls(plan=plan, host_urls=host_urls, bodies=bodies, api_bodies=api_bodies)

    def bump(self, *, request: bool = False, connection: bool = False) -> None:
        with self.stats_lock:
            if request:
                self.requests_served += 1
            if connection:
                self.connections_opened += 1


def _make_handler(content: SiteContent, host_index: int) -> type[BaseHTTPRequestHandler]:
    plan = content.plan
    spec = plan.spec
    n = len(plan.pages)
    bandwidth = spec.bandwidth_bytes_per_s

    class SyntheticHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive (Content-Length on every reply)
        disable_nagle_algorithm = True  # avoid Nagle + delayed-ACK stalls on Windows

        def setup(self) -> None:
            super().setup()
            content.bump(connection=True)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _reply(
            self,
            status: int,
            body: bytes,
            content_type: str,
            *,
            throttle: bool = False,
        ) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not body:
                    return
                if not throttle or bandwidth <= 0:
                    self.wfile.write(body)
                    return
                start = time.perf_counter()
                chunk = 65536
                for offset in range(0, len(body), chunk):
                    self.wfile.write(body[offset : offset + chunk])
                    due = start + (offset + chunk) / bandwidth
                    delay = due - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                self.close_connection = True

        def do_GET(self) -> None:  # noqa: N802
            content.bump(request=True)
            path = self.path.split("?", 1)[0]
            if path == "/robots.txt":
                self._reply(200, b"User-agent: *\nAllow: /\n", "text/plain; charset=utf-8")
                return
            if path.startswith("/api/page/") and path.endswith(".json"):
                try:
                    pid = int(path[len("/api/page/") : -len(".json")])
                except ValueError:
                    pid = -1
                body = content.api_bodies.get(pid)
                if body is None or pid % plan.n_hosts != host_index:
                    self._reply(404, b'{"error":"not found"}', "application/json")
                    return
                time.sleep(plan.pages[pid].latency_ms / 1000.0)
                self._reply(200, body, "application/json", throttle=True)
                return
            if path.startswith("/p/"):
                try:
                    pid = int(path[3:])
                except ValueError:
                    pid = -1
                if pid < 0 or pid >= n or pid % plan.n_hosts != host_index:
                    self._reply(404, b"<html><body>Not Found</body></html>", "text/html; charset=utf-8")
                    return
                page = plan.pages[pid]
                if page.kind == KIND_HANG:
                    time.sleep(spec.hang_ms / 1000.0)
                else:
                    time.sleep(page.latency_ms / 1000.0)
                self._reply(
                    page.status,
                    content.bodies[pid],
                    "text/html; charset=utf-8",
                    throttle=True,
                )
                return
            self._reply(404, b"<html><body>Not Found</body></html>", "text/html; charset=utf-8")

    return SyntheticHandler


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128  # default 5 is too small for 12+ concurrent clients

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Client disconnects during throttled sends are expected; stay quiet.
        return


class SyntheticSite:
    """In-process synthetic site (one ThreadingHTTPServer per host port).

    Use for tests. For timing use :class:`SyntheticSiteProcess`, which keeps
    server threads out of the crawler's interpreter (no GIL contention).
    """

    def __init__(self, spec: SiteSpec, *, bind: str = "127.0.0.1") -> None:
        self.spec = spec
        self.plan = build_plan(spec)
        self.bind = bind
        self.servers: list[ThreadingHTTPServer] = []
        self.threads: list[threading.Thread] = []
        self.host_urls: list[str] = []
        self.content: SiteContent | None = None

    def __enter__(self) -> SyntheticSite:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def start(self) -> None:
        sockets_servers = []
        for _ in range(self.plan.n_hosts):
            server = _QuietThreadingHTTPServer((self.bind, 0), BaseHTTPRequestHandler)
            sockets_servers.append(server)
            self.host_urls.append(f"http://{self.bind}:{server.server_address[1]}")
        self.content = SiteContent.build(self.plan, self.host_urls)
        for idx, server in enumerate(sockets_servers):
            server.RequestHandlerClass = _make_handler(self.content, idx)
            thread = threading.Thread(
                target=server.serve_forever, name=f"site-host-{idx}", daemon=True
            )
            thread.start()
            self.servers.append(server)
            self.threads.append(thread)

    def stop(self) -> None:
        for server in self.servers:
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=2)
        self.servers.clear()
        self.threads.clear()

    def url_of(self, page_id: int) -> str:
        return self.host_urls[page_id % self.plan.n_hosts] + self.plan.path_of(page_id)

    def seed_urls(self) -> list[str]:
        return [self.url_of(pid) for pid in self.plan.seed_ids()]

    def describe(self) -> dict[str, Any]:
        return describe_site(self.plan, self.host_urls)


def describe_site(plan: SitePlan, host_urls: list[str]) -> dict[str, Any]:
    sizes = [p.target_bytes for p in plan.pages]
    return {
        "spec": plan.spec.to_dict(),
        "fingerprint": plan.spec.fingerprint(),
        "hosts": host_urls,
        "n_pages": len(plan.pages),
        "n_missing_links": len(plan.missing_ids),
        "kind_counts": plan.kind_counts(),
        "size_class_counts": plan.size_class_counts(),
        "total_target_bytes": int(sum(sizes)),
        "reachable_rows": len(plan.reachable_ids()),
    }


class SyntheticSiteProcess:
    """Run the synthetic site in a child Python process; exposes the same URL helpers.

    The child exits when its stdin closes, so a crashed or interrupted parent
    never leaves an orphan server bound to loopback ports.
    """

    def __init__(
        self,
        spec: SiteSpec,
        *,
        python: str | None = None,
        startup_timeout: float = 300.0,
    ) -> None:
        self.spec = spec
        self.plan = build_plan(spec)
        self.python = python or sys.executable
        self.startup_timeout = startup_timeout
        self.proc: subprocess.Popen[str] | None = None
        self.host_urls: list[str] = []
        self.info: dict[str, Any] = {}

    def __enter__(self) -> SyntheticSiteProcess:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def start(self) -> None:
        cmd = [
            self.python,
            "-m",
            "experiments.synthetic_site",
            "serve",
            "--spec-json",
            json.dumps(self.spec.to_dict()),
        ]
        repo_root = Path(__file__).resolve().parent.parent
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            cwd=str(repo_root),
        )
        result: dict[str, Any] = {}

        def _read_ready() -> None:
            assert self.proc is not None and self.proc.stdout is not None
            line = self.proc.stdout.readline()
            if line:
                try:
                    result.update(json.loads(line))
                except json.JSONDecodeError:
                    result["error"] = line

        reader = threading.Thread(target=_read_ready, daemon=True)
        reader.start()
        reader.join(self.startup_timeout)
        if not result.get("ready"):
            self.stop()
            raise RuntimeError(f"synthetic site process failed to start: {result!r}")
        self.info = result
        self.host_urls = list(result["hosts"])

    def stop(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=10)
        except (subprocess.TimeoutExpired, OSError):
            proc.kill()
            proc.wait(timeout=10)

    def url_of(self, page_id: int) -> str:
        return self.host_urls[page_id % self.plan.n_hosts] + self.plan.path_of(page_id)

    def seed_urls(self) -> list[str]:
        return [self.url_of(pid) for pid in self.plan.seed_ids()]

    def describe(self) -> dict[str, Any]:
        return describe_site(self.plan, self.host_urls)


def crawl_kwargs_for(spec: SiteSpec) -> dict[str, Any]:
    """Crawler settings under which the whole synthetic site is crawled.

    max_pages/max_per_host/max_depth are set high enough never to bind, so
    level-BFS and streaming frontiers visit the same URL set. Politeness delay
    is 0 because all origins are our own loopback servers; per-host politeness
    is exercised separately (tests and the dashboard), not in speedup runs.
    max_bytes is raised above the 3 MB page ceiling so no page is truncated.
    """
    largest = max((c.max_bytes for c in spec.size_mix), default=0)
    return {
        "max_depth": 64,
        "max_pages": 10**7,
        "max_per_host": 10**7,
        "same_domain": True,
        "min_delay": 0.0,
        "timeout": 30.0,
        "max_retries": 0,
        "respect_robots": True,
        "max_bytes": max(4 * 1024 * 1024, largest + 1024 * 1024),
    }


def _serve_forever_until_stdin_closes(spec: SiteSpec, bind: str) -> int:
    site = SyntheticSite(spec, bind=bind)
    t0 = time.perf_counter()
    site.start()
    info = site.describe()
    info.update({"ready": True, "build_s": round(time.perf_counter() - t0, 3)})
    sys.stdout.write(json.dumps(info) + "\n")
    sys.stdout.flush()
    try:
        # Blocks until the parent closes our stdin (or dies).
        sys.stdin.read()
    except KeyboardInterrupt:
        pass
    finally:
        site.stop()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic multi-host website server.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="Serve a site until stdin closes.")
    serve.add_argument("--preset", choices=sorted(PRESETS), default="small")
    serve.add_argument("--spec-json", default=None, help="Full SiteSpec as JSON (overrides --preset).")
    serve.add_argument("--pages", type=int, default=None, help="Override n_pages.")
    serve.add_argument("--seed", type=int, default=None)
    serve.add_argument("--bind", default="127.0.0.1")
    describe = sub.add_parser("describe", help="Print the plan summary without serving.")
    describe.add_argument("--preset", choices=sorted(PRESETS), default="small")
    describe.add_argument("--pages", type=int, default=None)
    describe.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    if getattr(args, "spec_json", None):
        spec = SiteSpec.from_dict(json.loads(args.spec_json))
    else:
        overrides: dict[str, Any] = {}
        if args.pages is not None:
            overrides["n_pages"] = args.pages
        if args.seed is not None:
            overrides["seed"] = args.seed
        spec = get_preset(args.preset, **overrides)

    if args.cmd == "describe":
        print(json.dumps(describe_site(build_plan(spec), []), indent=2))
        return 0
    return _serve_forever_until_stdin_closes(spec, args.bind)


if __name__ == "__main__":
    sys.exit(main())
