"""Per-page route choice between fetch and parse (final project, step 2).

After a page is fetched, the fetch thread calls ``choose_route`` on the raw
bytes and the page goes one of four ways:

    inline  parse in the fetch thread itself (small or non-HTML pages: sending
            them to a process costs more in pickling and queueing than parsing)
    pool    whole-page parse in the parse pool (CPU-heavy pages)
    split   cut at safe points and parse the pieces across the pool
            (large pages with enough safe cut points, crawler/intrapage.py)
    render  looks JavaScript-dependent: parsed inline; the existing render
            follow-up (``--render``) then decides whether to run a browser

Modes:
    adaptive  uses size, tag density, safe-cut count and content type
    static    one fixed size threshold chosen before the crawl, nothing else
              (the "static allocation" baseline: >= threshold -> pool, else inline)

``choose_route`` is a pure function of the page bytes and the config, so it is
safe to call from any fetch thread; it never touches shared state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from crawler.intrapage import decode_html, split_points

ROUTES: tuple[str, ...] = ("inline", "pool", "split", "render")
ROUTER_MODES: tuple[str, ...] = ("off", "static", "adaptive")

# Cheap markers of a client-rendered page: an empty app root plus a script.
_APP_ROOT_RE = re.compile(rb'id\s*=\s*["\'](root|app|__next|__nuxt)["\']\s*>\s*</', re.I)
_SCRIPT_RE = re.compile(rb"<script\b", re.I)


DEFAULT_INLINE_MAX_BYTES = 32_000    # at or below: parse inline
DEFAULT_SPLIT_MIN_BYTES = 1_000_000  # at or above: try to split
DEFAULT_SPLIT_MIN_CUTS = 8           # fewer safe cuts than this: whole page to pool
DEFAULT_STATIC_THRESHOLD_BYTES = 32_000


@dataclass(frozen=True, slots=True)
class RouterConfig:
    mode: str = "adaptive"
    inline_max_bytes: int = DEFAULT_INLINE_MAX_BYTES
    split_min_bytes: int = DEFAULT_SPLIT_MIN_BYTES
    split_min_cuts: int = DEFAULT_SPLIT_MIN_CUTS
    static_threshold_bytes: int = DEFAULT_STATIC_THRESHOLD_BYTES

    def __post_init__(self) -> None:
        if self.mode not in ROUTER_MODES:
            raise ValueError(f"router mode must be one of {ROUTER_MODES}, got {self.mode!r}")
        for name in ("inline_max_bytes", "split_min_bytes", "split_min_cuts", "static_threshold_bytes"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")


def looks_dynamic(raw: bytes) -> bool:
    """Empty SPA root plus a script tag, on a page with little markup."""
    return len(raw) < 64_000 and bool(_APP_ROOT_RE.search(raw)) and bool(_SCRIPT_RE.search(raw))


def choose_route(raw: bytes, content_type: str, cfg: RouterConfig) -> str:
    size = len(raw)
    if "html" not in (content_type or "html").lower():
        return "inline"
    if cfg.mode == "static":
        return "pool" if size >= cfg.static_threshold_bytes else "inline"
    if looks_dynamic(raw):
        return "render"
    if size >= cfg.split_min_bytes:
        html = decode_html(raw)
        found = split_points(html) if html is not None else None
        if found is not None and len(found[1]) >= cfg.split_min_cuts:
            return "split"
        return "pool"
    if size <= cfg.inline_max_bytes:
        return "inline"
    return "pool"
