"""Step 8: a small local dashboard for the crawler.

    py -3.14 -m dashboard.app            # http://127.0.0.1:8000

Pages (one HTML file, Chart.js from a CDN, no build step):
    launch   start a crawl of a local synthetic site (preset, workers, parse mode, route)
    live     Server-Sent Events: per-worker timeline, route counts, host delays
    results  any results/*/summary.csv as a table
    corpus   pages of the last crawl (title, words, links, route) with a filter

Synchronization (the coordinator still owns all crawl state):
    The crawl runs in one background thread. Its EventEmitter calls
    EventBridge.publish from crawler threads; publish only does put_nowait into
    one bounded queue.Queue per SSE client (dropping events if a client is slow,
    counted in `dropped`), so the crawl never waits for the browser. Each SSE
    response reads its own queue. The last results list is replaced as a whole
    under `_lock` when the crawl finishes; handlers only read it.
"""

from __future__ import annotations

import asyncio
import csv
import json
import queue
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from crawler.common import UrlEntry
from crawler.events import EventEmitter
from crawler.parallel import crawl_entries_parallel
from crawler.router import RouterConfig
from experiments.synthetic_site import PRESETS, SyntheticSite, crawl_kwargs_for, get_preset

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"


class EventBridge:
    """Fan-out from crawler threads to SSE clients without blocking the crawl."""

    def __init__(self, maxsize: int = 10_000) -> None:
        self._lock = threading.Lock()
        self._clients: list[queue.Queue] = []
        self.maxsize = maxsize
        self.dropped = 0

    def add(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=self.maxsize)
        with self._lock:
            self._clients.append(q)
        return q

    def remove(self, q: queue.Queue) -> None:
        with self._lock:
            self._clients = [c for c in self._clients if c is not q]

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            clients = list(self._clients)
        for q in clients:
            try:
                q.put_nowait(event)
            except queue.Full:
                with self._lock:
                    self.dropped += 1


class CrawlRequest(BaseModel):
    size: str = "tiny"
    workers: int = 4
    parse_mode: str = "inline"
    parse_workers: int = 2
    route: str = "off"


bridge = EventBridge()
_lock = threading.Lock()
_state: dict[str, Any] = {"running": False, "results": [], "summary": None}

app = FastAPI(title="Parallel Web Crawler dashboard")


def _run_crawl(req: CrawlRequest) -> None:
    emitter = EventEmitter()
    emitter.subscribe(bridge.publish)
    spec = get_preset(req.size)
    t0 = time.perf_counter()
    try:
        with SyntheticSite(spec) as site:
            entries = [UrlEntry(i + 1, u) for i, u in enumerate(site.seed_urls())]
            kwargs = dict(crawl_kwargs_for(spec), frontier_mode="level", max_workers=req.workers, on_event=emitter)
            if req.parse_mode != "inline":
                kwargs.update(parse_mode=req.parse_mode, parse_workers=req.parse_workers,
                              router=RouterConfig(mode=req.route))
            results = crawl_entries_parallel(entries, **kwargs)
        summary = {"pages": len(results), "wall_s": round(time.perf_counter() - t0, 3), **req.model_dump()}
        with _lock:
            _state.update(results=results, summary=summary)
        bridge.publish({"type": "dashboard_done", **summary})
    except Exception as exc:  # report to the page instead of dying silently
        bridge.publish({"type": "dashboard_error", "error": repr(exc)})
    finally:
        with _lock:
            _state["running"] = False


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/presets")
def presets() -> list[str]:
    return [p for p in ("tiny", "small", "medium") if p in PRESETS]


@app.post("/api/crawl")
def start_crawl(req: CrawlRequest) -> dict[str, Any]:
    if req.size not in PRESETS:
        raise HTTPException(400, f"unknown size {req.size}")
    if req.parse_mode not in ("inline", "thread", "process"):
        raise HTTPException(400, "parse_mode must be inline, thread or process")
    with _lock:
        if _state["running"]:
            raise HTTPException(409, "a crawl is already running")
        _state["running"] = True
    threading.Thread(target=_run_crawl, args=(req,), daemon=True).start()
    return {"started": True}


@app.get("/api/events")
async def events() -> StreamingResponse:
    q = bridge.add()

    async def stream():
        try:
            while True:
                batch = []
                try:
                    while len(batch) < 500:
                        batch.append(q.get_nowait())
                except queue.Empty:
                    pass
                for ev in batch:
                    yield f"data: {json.dumps(ev, default=str)}\n\n"
                if not batch:
                    yield ": ping\n\n"
                    await asyncio.sleep(0.25)
        finally:
            bridge.remove(q)

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/api/status")
def status() -> dict[str, Any]:
    with _lock:
        return {"running": _state["running"], "summary": _state["summary"], "dropped": bridge.dropped}


@app.get("/api/pages")
def pages() -> list[dict[str, Any]]:
    with _lock:
        results = list(_state["results"])
    return [{"url": r.url, "status": r.status, "title": r.title, "words": r.word_count,
             "links": len(r.links), "route": r.route, "worker": r.worker, "depth": r.depth} for r in results]


@app.get("/api/graph")
def graph(limit: int = 300) -> dict[str, Any]:
    """Link graph of the last crawl with serial PageRank, plus duplicate clusters."""
    import numpy as np

    from analytics import pagerank

    with _lock:
        results = list(_state["results"])
    index = {r.url: i for i, r in enumerate(results)}
    src, dst = [], []
    for i, r in enumerate(results):
        for link in r.links:
            j = index.get(link.get("url", ""))
            if j is not None and j != i:
                src.append(i)
                dst.append(j)
    ranks = [1.0 / len(results)] * len(results) if results else []
    if results:
        g = pagerank.Graph.from_edges(len(results), np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64))
        ranks = pagerank.pagerank_serial(g).ranks.tolist()
    top = sorted(range(len(results)), key=lambda i: -ranks[i])[:limit]
    keep = set(top)
    clusters: dict[str, list[str]] = {}
    for r in results:
        if r.content_hash:
            clusters.setdefault(r.content_hash, []).append(r.url)
    return {
        "nodes": [{"id": i, "url": results[i].url, "rank": ranks[i]} for i in top],
        "edges": [{"from": s, "to": d} for s, d in zip(src, dst) if s in keep and d in keep],
        "duplicates": [urls for urls in clusters.values() if len(urls) > 1],
        "total_nodes": len(results), "total_edges": len(src),
    }


@app.get("/api/results")
def result_files() -> list[str]:
    return sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "results").glob("*/summary*.csv"))


@app.get("/api/results/{name:path}")
def result_table(name: str) -> list[dict[str, str]]:
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT / "results") or path.suffix != ".csv" or not path.is_file():
        raise HTTPException(404, "not a results csv")
    with path.open(encoding="utf-8") as h:
        return list(csv.DictReader(h))


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
