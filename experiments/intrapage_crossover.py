"""Where does intra-page divide-and-conquer start to pay off?

For generated pages of growing size, compare
  whole : extract_full_page_data(bytes)                    (one parse)
  split : decode + split into k fragments + parse them on a warm
          process pool + merge (crawler.intrapage.extract_split)
Timed region: bytes in -> ExtractedPageData out, per page, in the
coordinator. Pool start-up is excluded (pool is warm). Every split result
is checked for equality with the whole-page result.

    py -3.14 -m experiments.intrapage_crossover               # -> results/intrapage/
    py -3.14 -m experiments.intrapage_crossover --quick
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
from typing import Sequence

from crawler.common import extract_full_page_data
from crawler.intrapage import extract_split
from crawler.pipeline import warm_parse_worker

SIZES_KB = (2, 4, 8, 16, 64, 128, 256, 512, 1024, 2048, 4096)
CHUNKS = (2, 4, 8)
FIELDS = ("size_kb", "bytes", "method", "chunks", "chunks_used", "rep", "wall_s", "equal")


def make_page(target_bytes: int, seed: int = 440) -> bytes:
    """Article-like page: nav list, sections of headings, paragraphs with links, images."""
    rng = random.Random(f"{seed}:{target_bytes}")
    words = [f"w{rng.randrange(5000)}" for _ in range(4000)]
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Size test</title>',
        '<meta name="description" content="crossover page"></head><body>',
        '<nav><ul>' + "".join(f'<li><a href="/n{i}">nav {i}</a></li>' for i in range(20)) + "</ul></nav><main>",
    ]
    size = sum(map(len, parts))
    i = 0
    while size < target_bytes:
        sec = [f"<section><h2>Section {i}</h2>"]
        for j in range(6):
            text = " ".join(rng.choice(words) for _ in range(60))
            sec.append(f'<p>{text} <a href="/p/{i}/{j}">link {i}.{j}</a> <b>{rng.choice(words)}</b></p>')
        sec.append(f'<img src="/img/{i}.png" alt="figure {i}"></section>')
        chunk = "".join(sec)
        parts.append(chunk)
        size += len(chunk)
        i += 1
    parts.append("</main><script>var x = '<div>';</script></body></html>")
    return "".join(parts).encode("utf-8")


def run(sizes_kb: Sequence[int], chunks: Sequence[int], reps: int, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    failures = 0
    workers = max(chunks)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(warm_parse_worker, range(workers)))
        for kb in sizes_kb:
            page = make_page(kb * 1024)
            ref = extract_full_page_data(page, base_url="http://x/")  # untimed warm-up + reference
            for rep in range(reps):
                plan = [("whole", 1)] + [("split", k) for k in chunks]
                random.Random(f"{kb}:{rep}").shuffle(plan)
                for method, k in plan:
                    gc.collect()
                    t0 = time.perf_counter()
                    if method == "whole":
                        data, used = extract_full_page_data(page, base_url="http://x/"), 1
                    else:
                        data, used = extract_split(page, base_url="http://x/", max_chunks=k, executor=pool)
                    wall = time.perf_counter() - t0
                    equal = data == ref
                    failures += not equal
                    rows.append({"size_kb": kb, "bytes": len(page), "method": method, "chunks": k,
                                 "chunks_used": used, "rep": rep, "wall_s": round(wall, 6), "equal": equal})
            print(f"{kb:5d} KB done", flush=True)
    with (out / "raw.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for kb in sizes_kb:
        whole = [r["wall_s"] for r in rows if r["size_kb"] == kb and r["method"] == "whole"]
        for k in (1, *chunks):
            ts = [r["wall_s"] for r in rows if r["size_kb"] == kb and r["chunks"] == k and (r["method"] == "whole") == (k == 1)]
            summary.append({
                "size_kb": kb, "chunks": k, "n": len(ts), "mean_s": statistics.mean(ts),
                "std_s": statistics.stdev(ts) if len(ts) > 1 else "",
                "speedup_vs_whole": statistics.mean(whole) / statistics.mean(ts),
            })
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    _plot(summary, chunks, out / "intrapage_crossover.png", reps)
    for k in chunks:
        wins = [s["size_kb"] for s in summary if s["chunks"] == k and s["speedup_vs_whole"] > 1.0]
        print(f"k={k}: split faster than whole at sizes (KB): {wins or 'none'}")
    print(f"{len(rows)} runs, {failures} equality failures -> {out}")
    return 1 if failures else 0


def _plot(summary: list[dict], chunks: Sequence[int], path: Path, reps: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#257de0", "#f47230", "#00b894")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1)
    ax.annotate("whole-page parse = 1.0", xy=(min(s["size_kb"] for s in summary), 1.0), xytext=(0, 5), textcoords="offset points", color="#666666", fontsize=8)
    for color, k in zip(colors, chunks):
        pts = [(s["size_kb"], s["speedup_vs_whole"]) for s in summary if s["chunks"] == k]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", markersize=5, linewidth=2, color=color, label=f"split, k = {k} fragments")
    ax.set_xscale("log", base=2)
    ax.set_xticks([s["size_kb"] for s in summary if s["chunks"] == 1])
    ax.set_xticklabels([str(s["size_kb"]) for s in summary if s["chunks"] == 1])
    ax.set_xlabel("page size (KB, log scale)", color="#191919")
    ax.set_ylabel("speedup vs whole-page parse", color="#191919")
    ax.set_title("Intra-page divide and conquer: crossover by page size", color="#191919")
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
    fig.text(0.01, 0.01, f"Source: summary.csv; mean of n = {reps} runs per point; warm process pool", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sizes-kb", nargs="+", type=int, default=list(SIZES_KB))
    parser.add_argument("--chunks", nargs="+", type=int, default=list(CHUNKS))
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--out", default="results/intrapage")
    parser.add_argument("--quick", action="store_true", help="3 sizes, k=2, 1 rep (smoke test).")
    args = parser.parse_args(argv)
    if args.quick:
        args.sizes_kb, args.chunks, args.reps = [16, 64, 256], [2], 1
    if any(k < 2 for k in args.chunks):
        parser.error("--chunks values must be >= 2")
    return run(args.sizes_kb, args.chunks, args.reps, Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
