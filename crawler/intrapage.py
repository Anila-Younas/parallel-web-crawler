"""Intra-page divide-and-conquer extraction for very large HTML pages.

Divide: decode once, then a linear regex scan of <body> keeps the stack of
        open elements (void elements, comments, raw-text elements such as
        <script> and self-closing tags handled) and records offsets just
        before an opening tag whose open ancestors are all plain block
        containers (div, main, section, ul, ...). Up to k-1 of those offsets, nearest to equal-size
        targets, become cut points. Chunk 0 holds <head> and the <body> tag.
Conquer: every chunk is parsed independently with the normal extractor
        (``extract_page_parts``) - in parallel when an executor is given.
Combine: fields merge in document order: first title/meta/canonical, the
        <html lang> of chunk 0, concatenated headings/links/images, summed
        link counts, whitespace-joined text.

Safety: the scan is conservative. Inside tables, list items, inline
formatting or an unclosed <p> no cut is placed; stray end tags are ignored,
as HTML parsers do. Pages whose merged
visible text is under 200 characters are re-parsed whole, because the
dynamic-page heuristic needs the full DOM. Equality with whole-page parsing is
checked in tests/test_intrapage.py and by experiments/intrapage_crossover.py.
"""

from __future__ import annotations

import bisect
import os
import re
import threading
import time
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Sequence

from bs4 import UnicodeDammit

from crawler.common import (
    ExtractedPageData,
    PageParts,
    _normalize_whitespace,
    assemble_page_data,
    extract_full_page_data,
    extract_page_parts,
)

DEFAULT_SPLIT_MIN_BYTES = 0  # 0 = disabled
_VOID = frozenset("area base br col embed hr img input link meta param source track wbr".split())
_SAFE_CONTAINERS = frozenset(
    "main div section article header footer nav aside blockquote center ul ol dl".split()
)
_RAW = r"script|style|textarea|title|xmp|iframe|noembed|noframes|plaintext"
_BODY_RE = re.compile(r"<body\b(?:[^>\"']|\"[^\"]*\"|'[^']*')*>", re.I)
_TOKEN_RE = re.compile(
    r"<!--.*?-->"
    r"|<(?P<raw>" + _RAW + r")\b(?:[^>\"']|\"[^\"]*\"|'[^']*')*>.*?</(?P=raw)\s*>"
    r"|</(?P<close>[a-zA-Z][\w:-]*)\s*>"
    r"|<(?P<open>[a-zA-Z][\w:-]*)(?:[^>\"']|\"[^\"]*\"|'[^']*')*?(?P<selfclose>/?)>"
    r"|<![^>]*>",
    re.S | re.I,
)


@dataclass(frozen=True, slots=True)
class FragmentJob:
    html: str
    base_url: str


@dataclass(frozen=True, slots=True)
class FragmentOutput:
    parts: PageParts
    parse_ms: float
    worker: str


def decode_html(raw: bytes | str) -> str | None:
    if isinstance(raw, str):
        return raw
    return UnicodeDammit(raw, is_html=True).unicode_markup


def split_points(html: str) -> tuple[int, list[int]] | None:
    """Return (body_content_start, safe cut offsets) or None if no body.

    A cut is safe just before an opening tag whose open ancestors (inside
    <body>) are all plain block containers: a fragment then parses to the same
    strings, links, headings and images. Inside anything else (tables, lists
    items, inline formatting, foreign content, unclosed <p>) no cut is made.
    """
    m = _BODY_RE.search(html)
    if m is None:
        return None
    stack: list[str] = []
    unsafe = 0
    cuts: list[int] = []
    for tok in _TOKEN_RE.finditer(html, m.end()):
        close = tok.group("close")
        if close:
            name = close.lower()
            if name in ("body", "html"):
                break
            if name in _VOID or name not in stack:
                continue  # parsers ignore stray end tags
            while stack:
                top = stack.pop()
                unsafe -= top not in _SAFE_CONTAINERS
                if top == name:
                    break
            continue
        name = (tok.group("open") or tok.group("raw") or "").lower()
        if not name:
            continue  # comment / doctype
        if unsafe == 0:
            cuts.append(tok.start())
        if tok.group("open") and name not in _VOID and not tok.group("selfclose"):
            stack.append(name)
            unsafe += name not in _SAFE_CONTAINERS
    return m.end(), cuts


def split_html(html: str, max_chunks: int) -> list[str] | None:
    """Split into at most ``max_chunks`` well-formed pieces, or None."""
    if max_chunks < 2:
        return None
    found = split_points(html)
    if found is None:
        return None
    start, cands = found
    if not cands:
        return None
    span = len(html) - start
    chosen: list[int] = []
    for i in range(1, max_chunks):
        target = start + span * i // max_chunks
        j = bisect.bisect_left(cands, target)
        if j < len(cands) and (not chosen or cands[j] > chosen[-1]):
            chosen.append(cands[j])
    if not chosen:
        return None
    bounds = [0, *chosen, len(html)]
    return [html[a:b] for a, b in zip(bounds, bounds[1:])]


def merge_parts(parts: Sequence[PageParts]) -> PageParts | None:
    """Combine fragment parts in document order; None = re-parse whole page."""
    raw = _normalize_whitespace(" ".join(p.raw_visible_text for p in parts))
    if len(raw) < 200:
        return None

    def first(attr: str) -> str | None:
        return next((v for p in parts if (v := getattr(p, attr)) is not None), None)

    return PageParts(
        title=first("title"),
        meta_description=first("meta_description"),
        canonical_url=first("canonical_url"),
        html_lang=parts[0].html_lang,
        h1=tuple(h for p in parts for h in p.h1),
        h2=tuple(h for p in parts for h in p.h2),
        h3=tuple(h for p in parts for h in p.h3),
        link_count=sum(p.link_count for p in parts),
        links=tuple(link for p in parts for link in p.links),
        images=tuple(img for p in parts for img in p.images),
        embedded_text=_normalize_whitespace(" ".join(p.embedded_text for p in parts)),
        raw_visible_text=raw,
        dynamic_suspected=False,  # the heuristic is False whenever text >= 200 chars
    )


def parse_fragment(job: FragmentJob) -> FragmentOutput:
    """Module-level (picklable) conquer step for a pool worker."""
    t0 = time.perf_counter()
    parts = extract_page_parts(job.html, base_url=job.base_url)
    return FragmentOutput(parts, (time.perf_counter() - t0) * 1000.0, f"pid{os.getpid()}/{threading.current_thread().name}")


def extract_split(
    raw: bytes | str, *, base_url: str = "", max_chunks: int, executor: Executor | None = None
) -> tuple[ExtractedPageData, int]:
    """Divide-and-conquer extraction; returns (data, chunks used). chunks == 1
    means the page was parsed whole (no safe split or merge refused)."""
    html = decode_html(raw)
    chunks = split_html(html, max_chunks) if html is not None else None
    if not chunks:
        return extract_full_page_data(raw, base_url=base_url), 1
    jobs = [FragmentJob(c, base_url) for c in chunks]
    outs = list(executor.map(parse_fragment, jobs)) if executor else [parse_fragment(j) for j in jobs]
    merged = merge_parts([o.parts for o in outs])
    if merged is None:
        return extract_full_page_data(raw, base_url=base_url), 1
    return assemble_page_data(merged), len(chunks)
