"""Field-by-field comparison of crawl outputs (serial reference vs parallel run).

Two equivalence levels:

* ``exact`` (level-BFS frontier, any worker count / schedule): the ordered
  record lists must be identical on every deterministic field, including the
  BFS ``id``, ``depth`` and ``parent_url``. This holds because the coordinator
  rebuilds each level in input order after a barrier, regardless of which
  worker finished first.

* ``set`` (streaming / Mercator frontier): ids are assigned in *completion*
  order and a URL's recorded depth/parent is whichever discovery reached the
  coordinator first, so only the URL set and each URL's content fields are
  comparable. The URL sets are guaranteed equal only when neither
  ``max_pages`` nor ``max_depth`` truncates the crawl (see verify.py and
  tests/test_verify.py for the counterexamples when they do).

Timing/worker fields are never compared.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable, Sequence

from crawler.common import CrawlResult

IGNORED_FIELDS: tuple[str, ...] = (
    "fetch_duration",
    "fetch_ms",
    "parse_ms",
    "worker",
    "crawled_at",
    "etag",
    "last_modified",
    "change_status",
    "volatile",
    "raw_html",
)
CONTENT_FIELDS: tuple[str, ...] = (
    "url",
    "final_url",
    "status",
    "content_type",
    "title",
    "meta_description",
    "canonical_url",
    "html_lang",
    "h1",
    "h2",
    "h3",
    "word_count",
    "link_count",
    "links",
    "images",
    "page_size_bytes",
    "truncated",
    "content_hash",
    "text_sha256",
    "page_type",
    "error",
)
ORDER_FIELDS: tuple[str, ...] = ("id", "depth", "parent_url")
EXACT = "exact"
SET = "set"

_HEX_ADDR = re.compile(r"0x[0-9a-fA-F]+")


def normalize_error(error: str) -> str:
    """Drop object addresses (``<... object at 0x...>``) from exception text."""
    return _HEX_ADDR.sub("0x?", error or "")


def canonical_record(record: CrawlResult, *, level: str = EXACT) -> dict[str, Any]:
    """Deterministic, JSON-serializable view of a record for comparison."""
    out: dict[str, Any] = {
        "url": record.url,
        "final_url": record.final_url,
        "status": record.status,
        "content_type": record.content_type,
        "title": record.title,
        "meta_description": record.meta_description,
        "canonical_url": record.canonical_url,
        "html_lang": record.html_lang,
        "h1": list(record.h1),
        "h2": list(record.h2),
        "h3": list(record.h3),
        "word_count": record.word_count,
        "link_count": record.link_count,
        "links": [dict(link) for link in record.links],
        "images": [dict(img) for img in record.images],
        "page_size_bytes": record.page_size_bytes,
        "truncated": record.truncated,
        "content_hash": record.content_hash,
        "text_sha256": hashlib.sha256(record.text.encode("utf-8")).hexdigest(),
        "page_type": record.page_type,
        "error": normalize_error(record.error),
    }
    if level == EXACT:
        out["id"] = record.id
        out["depth"] = record.depth
        out["parent_url"] = record.parent_url
    return out


def _canonical_list(results: Sequence[CrawlResult], level: str) -> list[dict[str, Any]]:
    records = [canonical_record(r, level=level) for r in results]
    if level == SET:
        records.sort(key=lambda d: d["url"])
    return records


def results_digest(results: Sequence[CrawlResult], *, level: str = EXACT) -> str:
    """SHA-256 over the canonical record list (order-sensitive for ``exact``)."""
    blob = json.dumps(_canonical_list(results, level), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def compare_results(
    reference: Sequence[CrawlResult],
    candidate: Sequence[CrawlResult],
    *,
    level: str = EXACT,
    max_report: int = 10,
) -> list[str]:
    """Return human-readable mismatches (empty list means equivalent)."""
    if level not in (EXACT, SET):
        raise ValueError(f"level must be {EXACT!r} or {SET!r}")
    problems: list[str] = []
    ref = _canonical_list(reference, level)
    cand = _canonical_list(candidate, level)

    if level == SET:
        ref_urls = [d["url"] for d in ref]
        cand_urls = [d["url"] for d in cand]
        if len(set(cand_urls)) != len(cand_urls):
            problems.append("candidate contains duplicate URLs")
        missing = sorted(set(ref_urls) - set(cand_urls))
        extra = sorted(set(cand_urls) - set(ref_urls))
        if missing:
            problems.append(f"{len(missing)} URL(s) missing, e.g. {missing[:3]}")
        if extra:
            problems.append(f"{len(extra)} extra URL(s), e.g. {extra[:3]}")
        by_url = {d["url"]: d for d in cand}
        pairs = [(d, by_url[d["url"]]) for d in ref if d["url"] in by_url]
    else:
        if len(ref) != len(cand):
            problems.append(f"record count differs: {len(ref)} vs {len(cand)}")
        pairs = list(zip(ref, cand))

    for ref_d, cand_d in pairs:
        for key in ref_d:
            if ref_d[key] != cand_d.get(key):
                shown_ref = _short(ref_d[key])
                shown_cand = _short(cand_d.get(key))
                problems.append(
                    f"{ref_d['url']}: field {key!r} differs ({shown_ref} vs {shown_cand})"
                )
                if len(problems) >= max_report:
                    return problems
    return problems


def _short(value: Any, limit: int = 80) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def url_set(results: Iterable[CrawlResult]) -> set[str]:
    return {r.url for r in results}
