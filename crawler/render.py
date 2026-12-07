"""Optional Playwright rendering manager for dynamic JavaScript pages.

Architectural notes:
- Static pages have their primary content in the initial server HTML response.
- Dynamic pages build/hydrate content in the browser via JavaScript after load
  and/or mutate content over time.
- Playwright's synchronous API is NOT thread-safe, so RenderManager allocates a
  separate Playwright + Chromium browser instance per thread via threading.local()
  and caps concurrent renders with a threading.Semaphore(--render-workers).
- If Playwright is not installed, rendering degrades gracefully without crashing
  and emits at most one warning per crawl run.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from typing import Any

DEFAULT_RENDER_MODE: str = "auto"
DEFAULT_RENDER_WORKERS: int = 2
RENDER_MODES: tuple[str, ...] = ("off", "auto", "always")


def is_playwright_available() -> bool:
    """Return True if the optional playwright package is importable."""
    return importlib.util.find_spec("playwright") is not None


class RenderManager:
    """Thread-safe lifecycle and concurrency limiter for optional Playwright rendering."""

    def __init__(self, render_workers: int = DEFAULT_RENDER_WORKERS) -> None:
        if render_workers < 1:
            raise ValueError("render_workers must be >= 1")
        self.render_workers = render_workers
        self._semaphore = threading.Semaphore(render_workers)
        self._local = threading.local()
        self._cleanup_lock = threading.Lock()
        self._resources: list[tuple[Any, Any]] = []
        self._warned_missing = False

    def warn_missing_once(self) -> None:
        """Print a single warning if Playwright is requested but not installed."""
        with self._cleanup_lock:
            if self._warned_missing:
                return
            self._warned_missing = True
        print(
            "WARNING: Playwright is not installed; skipping JS rendering and "
            "keeping page_type=dynamic_suspected. Install optional dependencies "
            "via `pip install -r requirements-render.txt && playwright install chromium`.",
            file=sys.stderr,
        )

    def _get_thread_browser(self) -> Any:
        browser = getattr(self._local, "browser", None)
        if browser is not None:
            return browser

        from playwright.sync_api import sync_playwright

        pw_cm = sync_playwright()
        pw = pw_cm.start()
        browser = pw.chromium.launch(headless=True)
        self._local.pw = pw
        self._local.browser = browser
        with self._cleanup_lock:
            self._resources.append((pw, browser))
        return browser

    def render_url(self, url: str, *, timeout: float) -> tuple[str, str] | None:
        """Render url with headless Chromium, wait for DOM stability, return (html, final_url).

        Returns None if Playwright is not installed.
        """
        if not is_playwright_available():
            self.warn_missing_once()
            return None

        deadline = time.monotonic() + max(timeout, 1.0)
        timeout_ms = max(1000, int(timeout * 1000))

        with self._semaphore:
            browser = self._get_thread_browser()
            context = browser.new_context()
            page = context.new_page()
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)

                remaining_ms = max(250, int((deadline - time.monotonic()) * 1000))
                try:
                    page.wait_for_load_state("networkidle", timeout=min(remaining_ms, 5000))
                except Exception:
                    pass

                # Wait until DOM text length remains stable for 500ms or hard deadline hits.
                last_len = -1
                stable_since = time.monotonic()
                while time.monotonic() < deadline:
                    try:
                        current_len = page.evaluate(
                            "document.body ? document.body.innerText.trim().length : 0"
                        )
                    except Exception:
                        break
                    now = time.monotonic()
                    if current_len == last_len:
                        if now - stable_since >= 0.5:
                            break
                    else:
                        last_len = current_len
                        stable_since = now
                    time.sleep(0.1)

                return page.content(), page.url
            finally:
                page.close()
                context.close()

    def close(self) -> None:
        """Close all per-thread Playwright browsers and runtime instances."""
        with self._cleanup_lock:
            resources = list(self._resources)
            self._resources.clear()

        for pw, browser in resources:
            try:
                browser.close()
            except Exception:
                pass
            try:
                pw.stop()
            except Exception:
                pass

    def __enter__(self) -> RenderManager:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
