"""Step 5: does the split-vs-whole crossover depend on page STRUCTURE as well as size?

Four page shapes of the same byte sizes:
    sections   many small sections (the existing crossover page)
    few-large  a handful of very large sections
    deep       content nested 30 <div>s deep, short paragraphs
    table      one big table: no safe cut points inside it

For each (shape, size) we time an end-to-end whole-page parse against a split
parse (split + transfer + parse in a warm process pool + merge), check the
outputs are equal, and record how many safe cut points the page has.

    py -3.14 -m experiments.intrapage_structure --sizes-kb 128 512 2048 --chunks 4 --reps 3
"""

from __future__ import annotations

import argparse
import csv
import gc
import multiprocessing as mp
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Sequence

from crawler.common import extract_full_page_data
from crawler.intrapage import decode_html, extract_split, split_points
from crawler.pipeline import warm_parse_worker
from experiments.intrapage_crossover import make_page
from experiments.sysinfo import write_system_info

HEAD = '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Shape</title></head><body>'
TAIL = "</body></html>"


def _words(rng: random.Random, n: int) -> str:
    return " ".join(f"w{rng.randrange(5000)}" for _ in range(n))


def _fill(target: int, block: Callable[[int], str], head: str = HEAD, tail: str = TAIL) -> bytes:
    parts, size, i = [head], len(head) + len(tail), 0
    while size < target:
        b = block(i)
        parts.append(b)
        size += len(b)
        i += 1
    parts.append(tail)
    return "".join(parts).encode("utf-8")


def few_large(target: int) -> bytes:
    rng = random.Random(f"few:{target}")
    per = max(1, target // 4)  # about 4 sections whatever the size
    para = lambda j: f'<p>{_words(rng, 60)} <a href="/f/{j}">l{j}</a></p>'
    out, size, i = [HEAD], len(HEAD), 0
    while size < target:
        sec, s = [f"<section><h2>Part {i}</h2>"], 0
        while s < per and size + s < target:
            p = para(i * 1000 + len(sec))
            sec.append(p)
            s += len(p)
        sec.append("</section>")
        chunk = "".join(sec)
        out.append(chunk)
        size += len(chunk)
        i += 1
    out.append(TAIL)
    return "".join(out).encode("utf-8")


def deep(target: int) -> bytes:
    rng = random.Random(f"deep:{target}")
    return _fill(target, lambda i: "<div>" * 30 + f'<p>{_words(rng, 20)} <a href="/d/{i}">d{i}</a></p>' + "</div>" * 30)


def table(target: int) -> bytes:
    rng = random.Random(f"table:{target}")
    return _fill(target, lambda i: f'<tr><td>{i}</td><td>{_words(rng, 25)}</td><td><a href="/t/{i}">t{i}</a></td></tr>',
                 head=HEAD + "<table>", tail="</table>" + TAIL)


SHAPES: dict[str, Callable[[int], bytes]] = {"sections": make_page, "few-large": few_large, "deep": deep, "table": table}
FIELDS = ("shape", "size_kb", "bytes", "safe_cuts", "method", "chunks_used", "rep", "wall_s", "equal")


def run(shapes: Sequence[str], sizes_kb: Sequence[int], chunks: int, reps: int, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=chunks, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(warm_parse_worker, range(chunks)))
        for shape in shapes:
            for kb in sizes_kb:
                page = SHAPES[shape](kb * 1024)
                found = split_points(decode_html(page) or "")
                cuts = len(found[1]) if found else 0
                ref = extract_full_page_data(page, base_url="http://x/")
                for rep in range(reps):
                    for method in random.Random(f"{shape}:{kb}:{rep}").sample(["whole", "split"], 2):
                        gc.collect()
                        t0 = time.perf_counter()
                        if method == "whole":
                            data, used = extract_full_page_data(page, base_url="http://x/"), 1
                        else:
                            data, used = extract_split(page, base_url="http://x/", max_chunks=chunks, executor=pool)
                        wall = time.perf_counter() - t0
                        rows.append({"shape": shape, "size_kb": kb, "bytes": len(page), "safe_cuts": cuts,
                                     "method": method, "chunks_used": used, "rep": rep,
                                     "wall_s": round(wall, 6), "equal": data == ref})
                print(f"{shape:9s} {kb:5d} KB cuts={cuts}", flush=True)
    with (out / "raw.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = []
    for shape in shapes:
        for kb in sizes_kb:
            g = [r for r in rows if r["shape"] == shape and r["size_kb"] == kb]
            whole = statistics.mean(r["wall_s"] for r in g if r["method"] == "whole")
            split = statistics.mean(r["wall_s"] for r in g if r["method"] == "split")
            summary.append({"shape": shape, "size_kb": kb, "safe_cuts": g[0]["safe_cuts"],
                            "chunks_used": max(r["chunks_used"] for r in g if r["method"] == "split"),
                            "whole_s": round(whole, 4), "split_s": round(split, 4),
                            "speedup_split": round(whole / split, 3), "all_equal": all(r["equal"] for r in g)})
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s)
    write_system_info(out / "system_info.json", extra={"experiment": "intrapage_structure", "chunks": chunks, "reps": reps})
    return 0 if all(r["equal"] for r in rows) else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=list(SHAPES))
    ap.add_argument("--sizes-kb", nargs="+", type=int, default=[128, 512, 2048])
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="results/intrapage_structure")
    a = ap.parse_args(argv)
    return run(a.shapes, a.sizes_kb, a.chunks, a.reps, Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())
