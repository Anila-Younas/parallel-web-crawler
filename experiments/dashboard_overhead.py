"""Step 8: cost of live event streaming. Same crawl with on_event=None vs an
EventEmitter feeding the dashboard's EventBridge with one consumer thread that
JSON-encodes every event (what the SSE endpoint does).

    py -3.14 -m experiments.dashboard_overhead --size small --reps 3
"""

from __future__ import annotations

import argparse
import csv
import json
import queue
import statistics
import threading
import time
from pathlib import Path
from typing import Sequence

from crawler.common import UrlEntry
from crawler.events import EventEmitter
from crawler.parallel import crawl_entries_parallel
from dashboard.app import EventBridge
from experiments.synthetic_site import SyntheticSite, crawl_kwargs_for, get_preset
from experiments.sysinfo import write_system_info


def one_run(site, spec, workers: int, streaming: bool) -> tuple[float, int, int]:
    entries = [UrlEntry(i + 1, u) for i, u in enumerate(site.seed_urls())]
    kwargs = dict(crawl_kwargs_for(spec), frontier_mode="level", max_workers=workers)
    sent = [0]
    stop = threading.Event()
    bridge = EventBridge()
    if streaming:
        q = bridge.add()
        emitter = EventEmitter()
        emitter.subscribe(bridge.publish)
        kwargs["on_event"] = emitter

        def consume() -> None:
            while not stop.is_set() or not q.empty():
                try:
                    json.dumps(q.get(timeout=0.05), default=str)
                    sent[0] += 1
                except queue.Empty:
                    pass

        t = threading.Thread(target=consume, daemon=True)
        t.start()
    t0 = time.perf_counter()
    res = crawl_entries_parallel(entries, **kwargs)
    wall = time.perf_counter() - t0
    stop.set()
    if streaming:
        t.join()
    return wall, len(res), sent[0]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", default="small")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="results/dashboard_overhead")
    a = ap.parse_args(argv)
    spec = get_preset(a.size)
    rows = []
    with SyntheticSite(spec) as site:
        one_run(site, spec, a.workers, False)  # warm-up, untimed
        for rep in range(a.reps):
            for streaming in ((False, True) if rep % 2 == 0 else (True, False)):
                wall, pages, events = one_run(site, spec, a.workers, streaming)
                rows.append({"size": a.size, "workers": a.workers, "streaming": streaming, "rep": rep,
                             "wall_s": round(wall, 4), "pages": pages, "events": events})
                print(rows[-1], flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "raw.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    off = statistics.mean(r["wall_s"] for r in rows if not r["streaming"])
    on = statistics.mean(r["wall_s"] for r in rows if r["streaming"])
    print(f"off {off:.3f} s  on {on:.3f} s  overhead {100 * (on - off) / off:+.1f}%")
    write_system_info(out / "system_info.json", extra={"experiment": "dashboard_overhead", "size": a.size,
                                                       "workers": a.workers, "reps": a.reps})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
