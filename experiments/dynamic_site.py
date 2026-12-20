"""Step 6: dynamic content. Five local page types x three extraction methods.

Page types (served on 127.0.0.1 by a local ThreadingHTTPServer):
    static    content in the HTML
    react     empty <div id="root">, content only in window.__INITIAL_STATE__, drawn by JS
    ajax      empty container, content fetched from /api/items by JS after load
    delayed   content inserted by setTimeout after 1.5 s
    scroll    5 items in the HTML, 15 more loaded by JS in 3 batches while scrolling

Methods:
    plain     requests + visible HTML only (scripts removed, no JS)
    embedded  requests + the crawler's normal extraction, which also reads JSON state
              in the page (JSON-LD, __NEXT_DATA__, window.__INITIAL_STATE__)
    render    Playwright Chromium via crawler.render.RenderManager (skipped if not installed)

Completeness = share of the page's expected item tokens found in the text plus
expected item links found in the links. Cost = wall time, CPU time of this
process and its children (the browser), and peak RSS of both.

    py -3.14 -m experiments.dynamic_site --reps 3 --out results/dynamic
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Sequence

import psutil
import requests
from bs4 import BeautifulSoup

from crawler.common import extract_full_page_data
from crawler.render import RenderManager, is_playwright_available
from experiments.sysinfo import write_system_info

N_ITEMS = 20
PAGE_TYPES = ("static", "react", "ajax", "delayed", "scroll")
METHODS = ("plain", "embedded", "render")


def _items(lo: int, hi: int) -> list[dict]:
    return [{"id": i, "name": f"ITEM{i:03d} widget", "href": f"/item/{i}"} for i in range(lo, hi)]


def _li(items: list[dict]) -> str:
    return "".join(f'<li><a href="{it["href"]}">{it["name"]}</a></li>' for it in items)


_DRAW = "function draw(items,el){for(const it of items){const li=document.createElement('li');const a=document.createElement('a');a.href=it.href;a.textContent=it.name;li.appendChild(a);el.appendChild(li);}}"


def page_html(kind: str) -> str:
    head = f"<!doctype html><html><head><title>{kind} page</title></head><body><h1>{kind}</h1>"
    if kind == "static":
        body = f"<ul>{_li(_items(0, N_ITEMS))}</ul>"
    elif kind == "react":
        state = json.dumps({"items": _items(0, N_ITEMS)})
        body = (f'<div id="root"></div><script>window.__INITIAL_STATE__ = {state};</script>'
                f"<script>{_DRAW}const u=document.createElement('ul');document.getElementById('root').appendChild(u);"
                "draw(window.__INITIAL_STATE__.items,u);</script>")
    elif kind == "ajax":
        body = (f'<ul id="list"></ul><script>{_DRAW}fetch("/api/items").then(r=>r.json())'
                '.then(d=>draw(d.items,document.getElementById("list")));</script>')
    elif kind == "delayed":
        body = (f'<ul id="list"></ul><script>{_DRAW}const d={json.dumps({"items": _items(0, N_ITEMS)})};'
                'setTimeout(()=>draw(d.items,document.getElementById("list")),1500);</script>')
    elif kind == "scroll":
        body = (f'<ul id="list">{_li(_items(0, 5))}</ul><div style="height:3000px"></div><script>{_DRAW}let next=1;'
                'window.addEventListener("scroll",()=>{if(next>3)return;const n=next++;'
                'fetch("/api/more?page="+n).then(r=>r.json()).then(d=>draw(d.items,document.getElementById("list")));});'
                "</script>")
    else:
        raise ValueError(kind)
    return head + body + "</body></html>"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a: object) -> None:  # quiet
        pass

    def _send(self, body: str, ctype: str) -> None:
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0].strip("/")
        if path == "robots.txt":
            self._send("User-agent: *\nAllow: /\n", "text/plain")
        elif path == "api/items":
            time.sleep(0.2)
            self._send(json.dumps({"items": _items(0, N_ITEMS)}), "application/json")
        elif path == "api/more":
            n = int(self.path.split("page=")[-1])
            self._send(json.dumps({"items": _items(5 * n, 5 * n + 5)}), "application/json")
        elif path in PAGE_TYPES:
            self._send(page_html(path), "text/html; charset=utf-8")
        else:
            self.send_error(404)


class DynamicSite:
    def __enter__(self) -> "DynamicSite":
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a: object) -> None:
        self.server.shutdown()
        self.server.server_close()


def expected(kind: str) -> list[int]:
    return list(range(N_ITEMS))  # every type holds items 0..19 once fully loaded


def completeness(text: str, links: Sequence[str], kind: str) -> float:
    ids = expected(kind)
    found = sum(f"ITEM{i:03d}" in text for i in ids) + sum(any(l.endswith(f"/item/{i}") for l in links) for i in ids)
    return found / (2 * len(ids))


def _cpu_and_rss() -> tuple[float, float]:
    me = psutil.Process()
    procs = [me] + me.children(recursive=True)
    cpu = rss = 0.0
    for p in procs:
        try:
            t = p.cpu_times()
            cpu += t.user + t.system
            rss += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return cpu, rss / 1e6


def measure(site: DynamicSite, kind: str, method: str, render: RenderManager | None) -> dict:
    url = f"{site.base}/{kind}"
    cpu0, _ = _cpu_and_rss()
    t0 = time.perf_counter()
    if method == "render":
        assert render is not None
        html, _ = render.render_url(url, timeout=20)
        data = extract_full_page_data(html.encode("utf-8"), base_url=url)
        text = data.text
    elif method == "embedded":
        raw = requests.get(url, timeout=20).content
        data = extract_full_page_data(raw, base_url=url)
        text = data.text
    else:
        raw = requests.get(url, timeout=20).content
        soup = BeautifulSoup(raw, "lxml")
        for tag in soup(["script", "style"]):
            tag.decompose()
        text = soup.get_text(" ", strip=True)
        plain_links = [a["href"] for a in soup.find_all("a", href=True)]
    wall = time.perf_counter() - t0
    cpu1, rss = _cpu_and_rss()
    if method == "plain":
        links = plain_links
    else:
        links = [l.get("url", "") for l in data.links]
    return {"page_type": kind, "method": method, "wall_s": round(wall, 4), "cpu_s": round(cpu1 - cpu0, 4),
            "rss_mb": round(rss, 1), "completeness": round(completeness(text, links, kind), 3)}


def run(reps: int, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    methods = [m for m in METHODS if m != "render" or is_playwright_available()]
    rows: list[dict] = []
    with DynamicSite() as site, RenderManager(render_workers=1) as render:
        if "render" in methods:  # browser start-up, untimed
            render.render_url(f"{site.base}/static", timeout=30)
        for rep in range(reps):
            for kind in PAGE_TYPES:
                for method in methods:
                    rows.append({"rep": rep, **measure(site, kind, method, render)})
    with (out / "raw.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for kind in PAGE_TYPES:
        for m in methods:
            g = [r for r in rows if r["page_type"] == kind and r["method"] == m]
            summary.append({"page_type": kind, "method": m, "n": len(g),
                            "completeness": round(statistics.mean(r["completeness"] for r in g), 3),
                            "mean_wall_s": round(statistics.mean(r["wall_s"] for r in g), 4),
                            "mean_cpu_s": round(statistics.mean(r["cpu_s"] for r in g), 4),
                            "max_rss_mb": max(r["rss_mb"] for r in g)})
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s)
    if "render" not in methods:
        print("render skipped: Playwright is not installed")
    write_system_info(out / "system_info.json", extra={"experiment": "dynamic_site", "reps": reps, "methods": methods})
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="results/dynamic")
    a = ap.parse_args(argv)
    return run(a.reps, Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())
