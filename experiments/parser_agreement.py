"""Step 4 (correctness half): do html.parser and lxml extract the same data from the same pages?

Crawls a synthetic site once, re-downloads every HTML page, parses the same
bytes with both backends and counts, per extracted field, how many pages
differ, keeping one example per field. Timing is in experiments.gil_comparison.

    py -3.14 -m experiments.parser_agreement --size small --out results/parsers
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import requests

import crawler.common as common
from crawler.common import UrlEntry, extract_full_page_data
from crawler.sequential import crawl_entries_sequential
from experiments.synthetic_site import SyntheticSite, crawl_kwargs_for, get_preset

FIELDS = ("title", "meta_description", "canonical_url", "html_lang", "h1", "h2", "h3", "text",
          "word_count", "links", "images", "page_type", "content_hash")


def parse_with(backend: str, raw: bytes, url: str):
    saved = common.BS4_PARSER
    common.BS4_PARSER = backend  # read at call time by extract_full_page_data
    try:
        return extract_full_page_data(raw, base_url=url)
    finally:
        common.BS4_PARSER = saved


def compare(pages: list[tuple[str, bytes]]) -> dict:
    diff = {f: 0 for f in FIELDS}
    examples: dict[str, dict] = {}
    for url, raw in pages:
        a, b = parse_with("lxml", raw, url), parse_with("html.parser", raw, url)
        for f in FIELDS:
            va, vb = getattr(a, f, None), getattr(b, f, None)
            if va != vb:
                diff[f] += 1
                examples.setdefault(f, {"url": url, "lxml": str(va)[:200], "html.parser": str(vb)[:200]})
    return {"pages": len(pages), "pages_differing_per_field": diff, "examples": examples}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", default="small")
    ap.add_argument("--out", default="results/parsers")
    a = ap.parse_args(argv)
    spec = get_preset(a.size)
    with SyntheticSite(spec) as site:
        entries = [UrlEntry(i + 1, u) for i, u in enumerate(site.seed_urls())]
        res = crawl_entries_sequential(entries, frontier_mode="level", **crawl_kwargs_for(spec))
        pages = []
        with requests.Session() as s:
            for r in res:
                if not r.error and "html" in (r.content_type or ""):
                    pages.append((r.final_url or r.url, s.get(r.final_url or r.url, timeout=30).content))
    report = {"size": a.size, **compare(pages)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["pages_differing_per_field"]), f"over {report['pages']} pages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
