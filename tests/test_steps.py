"""Small offline tests for the final-project experiment helpers (steps 4-7)."""

from __future__ import annotations

import crawler.common as common
from experiments.parser_agreement import compare, parse_with


def test_parser_agreement_restores_backend_and_counts_fields() -> None:
    before = common.BS4_PARSER
    page = b"<html><head><title>T</title></head><body><h1>H</h1><p>some words <a href='/a'>a</a></p></body></html>"
    assert parse_with("html.parser", page, "http://x/").title == "T"
    assert common.BS4_PARSER == before
    rep = compare([("http://x/", page)])
    assert rep["pages"] == 1 and rep["pages_differing_per_field"]["title"] == 0


def test_dynamic_site_plain_vs_embedded() -> None:
    from experiments.dynamic_site import DynamicSite, measure

    with DynamicSite() as site:
        got = {(k, m): measure(site, k, m, None)["completeness"]
               for k in ("static", "react", "ajax", "scroll") for m in ("plain", "embedded")}
    assert got[("static", "plain")] == 1.0
    assert got[("react", "plain")] == 0.0 and got[("react", "embedded")] >= 0.5  # text from JSON, no links
    assert got[("ajax", "embedded")] == 0.0
    assert got[("scroll", "plain")] == 0.25  # 5 of 20 items in the HTML
