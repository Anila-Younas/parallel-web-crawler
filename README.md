# Parallel Web Crawling Using Python Multithreading

**Course Project — CSC-440 Parallel and Distributed Computing**  
*Department of Computer Science, Namal University Mianwali (Batch 2023–27, 7th Semester)*  
**Team:** Anila Younas (`NUM-BSCS-2023-05`), Shehr Bano (`NUM-BSCS-2023-11`), M. Shariq Khan (`NUM-BSCS-2023-39`)  
**Instructor:** Dr. Muzamil Ahmed

---

## Overview

This repository implements a complete **sequential baseline** and **`concurrent.futures.ThreadPoolExecutor` parallel** web crawler in Python. Beyond fetching single URLs, the crawler supports:

1. **Full structured data extraction** (`results.csv` scalar summary + `pages.jsonl` full text/headings/links/images + optional `--save-html` raw HTML archive).
2. **Deterministic level-by-level parallel BFS crawling** (`--depth`, `--max-pages`, `--same-domain`, `--max-per-host`).
3. **Static vs. dynamic page handling** (`page_type`, embedded JSON-LD/`__NEXT_DATA__`/`__INITIAL_STATE__` extraction, and optional Playwright rendering fallback via `--render`).
4. **Change detection for dynamic content** (noise-normalized SHA-256 hashing, `--snapshot-dir` with conditional `If-None-Match`/`If-Modified-Since` `304` support, `changes.csv`, `--stability-check`, and `--monitor-runs`).
5. **Uneven page-size resilience** (streaming `--max-bytes` cap, total per-request deadline, `--schedule {static-chunks,dynamic,largest-first}`, and per-worker utilization/imbalance metrics).

---

## Project Structure

```text
.
├── crawler/
│   ├── __init__.py                   # Package exports (lazy runner exports for clean -m execution)
│   ├── common.py                     # URL validation/normalization, BFS frontier, robots.txt, rate limiter, streaming fetch, extraction, CSV/JSONL
│   ├── render.py                     # Optional per-thread Playwright JS rendering manager (--render, --render-workers)
│   ├── snapshots.py                  # Noise-normalized hashing, snapshot persistence, conditional GET, difflib changes.csv
│   ├── sequential.py                 # Sequential baseline crawler and CLI
│   └── parallel.py                   # ThreadPoolExecutor parallel crawler and CLI (1..--worker-limit workers, ≤64)
├── tests/
│   ├── __init__.py
│   ├── conftest.py                   # Local ThreadingHTTPServer (static, js-app, next-data, changing, volatile, etag, huge, slow-drip, BFS site)
│   ├── test_crawler.py               # Core sequential vs parallel equivalence & error-handling tests (9 tests)
│   ├── test_features.py              # Extraction, BFS, dynamic detection, snapshots/304, streaming cap/deadline, scheduling tests (7 tests)
│   └── test_benchmark.py             # Offline benchmark CLI, scenario, oversized-batch, and output-path tests (3 tests)
├── benchmark.py                      # Local uniform, live internet, and local uneven benchmark suite
├── benchmark_results.csv             # Local uniform benchmark metrics
├── benchmark_system_info.json
├── benchmark_plot.png
├── benchmark_live_results.csv        # Live-internet benchmark metrics
├── benchmark_live_system_info.json
├── benchmark_live_plot.png
├── benchmark_uneven_results.csv      # Local uneven-size scheduling benchmark metrics
├── benchmark_uneven_system_info.json
├── benchmark_uneven_plot.png
├── sample_urls.txt                   # 121 verified public URLs across 121 distinct domains
├── sample_results_seq.csv            # Sample sequential crawl output (first 30 URLs of sample_urls.txt)
├── sample_results_par.csv            # Sample 4-worker parallel crawl output (first 30 URLs of sample_urls.txt)
├── DESIGN_NOTES.md                   # Concise architectural answers to professor review concerns
├── requirements.txt
├── requirements-render.txt           # Optional Playwright dependency
└── .gitignore                        # Excludes references/, caches, results.csv, pages.jsonl, changes.csv, pages/, snapshots/
```

---

## Setup

1. Create and activate a Python virtual environment (Python 3.10+ recommended; tested on Python 3.14.7):

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. Install core dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. *(Optional)* Install Playwright for JavaScript rendering (`--render auto` / `--render always`):

   ```bash
   pip install -r requirements-render.txt
   playwright install chromium
   ```
   *(If Playwright is not installed, the crawler never crashes; it flags JS-heavy pages as `dynamic_suspected` and prints a single warning.)*

4. *(Optional)* Clone the read-only study references locally (excluded by `.gitignore`):

   ```bash
   git clone https://github.com/10elements/crawler references/10elements-crawler
   git clone https://gist.github.com/71fc21fb10b8a112b741b7c152cb6248.git references/erikvanzijst-gist
   ```

---

## How to Run (All Modes & Commands)

### Crawling Commands

- **Normal run (seed URLs only, sequential & parallel):**
  ```bash
  python -m crawler.sequential sample_urls.txt -o results.csv
  python -m crawler.parallel sample_urls.txt -w 4 -o results.csv
  ```
- **Real BFS crawling (`--depth 2 --max-pages 100`):**
  ```bash
  python -m crawler.parallel sample_urls.txt --depth 2 --max-pages 100 -w 4 -o results.csv
  ```
- **Static vs. dynamic pages with JS fallback (`--render auto`):**
  ```bash
  python -m crawler.parallel sample_urls.txt --render auto --render-workers 2 -w 4 -o results.csv
  ```
- **Change detection, snapshots, & monitoring (`--snapshot-dir`, `--monitor-runs`):**
  ```bash
  python -m crawler.parallel sample_urls.txt --snapshot-dir snapshots --monitor-runs 3 --monitor-interval 10 --stability-check -w 4 -o results.csv
  ```
- **Uneven page sizes (`--schedule largest-first --max-bytes 2000000`):**
  ```bash
  python -m crawler.parallel sample_urls.txt --schedule largest-first --max-bytes 2000000 -w 4 -o results.csv
  ```

### All CLI Flags (`crawler.sequential` & `crawler.parallel`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-o`, `--output` | `results.csv` | Output CSV path (`pages.jsonl` and `changes.csv` are written beside it) |
| `--pages-jsonl` | `<output_dir>/pages.jsonl` | Full extracted record per page (headings, text, links, images) |
| `--save-html` | `False` | Save raw HTML files into `<output_dir>/pages/` |
| `--depth` | `0` | BFS link-following depth (`0` = input URLs only) |
| `--max-pages` | `200` | Maximum total pages crawled across BFS levels |
| `--same-domain` / `--no-same-domain` | `True` | Restrict BFS discovery to seed hostnames |
| `--max-per-host` | `50` | Maximum URLs queued per host in BFS mode |
| `--render` | `auto` | JS rendering fallback: `off`, `auto`, or `always` |
| `--render-workers` | `2` | Semaphore cap on concurrent Playwright browser renders |
| `--snapshot-dir` | `None` | Directory for URL snapshots (enables `If-None-Match`/`If-Modified-Since` `304` & `changes.csv`) |
| `--stability-check` | `False` | Fetch each page twice ~1 s apart to flag `volatile=true` |
| `--monitor-runs` | `1` | Re-crawl the URL list `N` times and print per-run change summary |
| `--monitor-interval` | `0.0` | Seconds to wait between monitoring runs |
| `--max-bytes` | `2097152` (2 MiB) | Streaming byte cap per response (`truncated=true` if exceeded) |
| `--schedule` *(parallel)* | `dynamic` | Scheduling strategy: `static-chunks`, `dynamic`, or `largest-first` |
| `-w`, `--workers` *(parallel)* | `4` | Worker threads, `1..--worker-limit`; prints a warning on stderr when above `os.cpu_count()` |
| `--worker-limit` *(parallel)* | `64` | Upper bound accepted for `--workers` (itself capped at 64) |
| `-t`, `--timeout` | `10.0` | Total per-request deadline / socket timeout (seconds) |
| `-d`, `--delay` | `0.1` | Polite per-host minimum delay (seconds) |
| `-r`, `--retries` | `0` | Bounded retries on transient timeouts, connection errors, or `429`/`5xx` |
| `--no-robots` | `False` | Disable `robots.txt` checking (enabled by default) |

### Output Files

- **`results.csv`**: Keeps original columns first (`id, url, title, status, link_count, fetch_duration, error`) followed by `final_url, content_type, meta_description, canonical_url, html_lang, h1_count, h2_count, h3_count, word_count, image_count, page_size_bytes, truncated, content_hash, page_type, fetch_ms, parse_ms, worker, crawled_at, depth, parent_url, etag, last_modified, change_status, volatile`.
- **`pages.jsonl`**: One JSON object per crawled URL with full `text`, `h1`/`h2`/`h3` lists, `links` (`{url, text, internal}`), and `images` (`{src, alt}`).
- **`changes.csv`** & **`snapshots/`**: Written by the main thread when `--snapshot-dir` or `--monitor-runs > 1` is active (`change_status`, `previous_hash`, `current_hash`, `added_lines`, `removed_lines` via `difflib`).
- **`sample_results_seq.csv` & `sample_results_par.csv`**: Committed real outputs from running sequential and 4-worker parallel crawls on the first `30` URLs of `sample_urls.txt` (`30/30` succeeded in both). *Note: live websites change continuously, so `title`, `link_count`, and `fetch_duration` can differ slightly between runs.*

### Tests & Benchmarks

```bash
# Offline test suite (no internet required; Playwright test skipped if not installed)
python -m pytest -v

# Local uniform benchmark (writes benchmark_results.csv, benchmark_plot.png)
python benchmark.py

# Live internet benchmark (writes benchmark_live_results.csv, benchmark_live_plot.png)
python benchmark.py --mode live --urls-file sample_urls.txt

# Quick live demo benchmark
python benchmark.py --mode live --sizes 10 30 --reps 2

# Local uneven page-size benchmark (writes benchmark_uneven_results.csv, benchmark_uneven_plot.png)
python benchmark.py --scenario uneven
```

---

## Assignment 3 Benchmark Harness (`experiments/`, `verify.py`)

Everything below runs offline against a **seeded synthetic multi-host site** served by a
separate local process (so server threads never share the crawler's GIL).

| File | Purpose |
|---|---|
| `experiments/synthetic_site.py` | Deterministic site generator + keep-alive HTTP/1.1 server (page-size mix, link graph, latency, bandwidth cap, dynamic `__NEXT_DATA__` pages, exact/near duplicates, slow / 500 / hang pages, dead links) |
| `experiments/run_matrix.py` | Serial + parallel runs for every size × p × rep; writes `raw_runs.csv`, `summary.csv`, `system_info.json`, `run_meta.json` |
| `experiments/plots.py` | Time, speedup (ideal + Amdahl fit), efficiency, Karp–Flatt PNGs from `summary.csv` |
| `experiments/compare.py` | Field-by-field output comparison used by the matrix and `verify.py` |
| `verify.py` | Serial vs parallel output verification: boundary cases + small/large sites |
| `scripts/*.ps1`, `Makefile` | Windows / Linux entry points |

**Input sizes** (presets; serial times measured on the reference machine are logged in
`docs/EXPERIMENT_LOG.md`): `small` = 40 pages, `medium` = 220 pages, `large` = 640 pages,
8 hosts, size mix 80 % ~5 KB / 15 % ~200 KB / 5 % ~2–3 MB, 40 ± 10 ms latency, 20 MB/s
per connection, seed 440. `tiny` (40 small pages, 5 ms latency) is for tests only.

**Timed region** (identical for every variant): `perf_counter()` around the crawl call only —
frontier/BFS bookkeeping, every fetch, every parse, and the coordinator's result collection
and ordering. Server start-up, warm-up, `gc.collect()`, verification and all file I/O are
outside it. Speedup uses `T_seq` = mean of the **true sequential** crawler (`seq`);
`threads` at p = 1 is reported separately to expose pool overhead.

**Metrics** (`summary.csv`): mean, sample std, min/max, CV, `S(p)=T_seq/T(p)`,
`E(p)=S/p`, Karp–Flatt `e(p)=(1/S−1/p)/(1−1/p)`, least-squares Amdahl serial fraction `f`
(fit of `T(p)/T_seq = f + (1−f)/p`), and the Amdahl-predicted speedup next to the measured one.
Every timed run is verified against an untimed serial reference (`verified` column).

```powershell
# Windows (PowerShell). Use -Python "py -3.14t" for the free-threaded build.
powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1
powershell -ExecutionPolicy Bypass -File scripts\verify.ps1            # add -Quick for a 1-minute check
powershell -ExecutionPolicy Bypass -File scripts\run_experiments.ps1   # full matrix + env evidence + plots
powershell -ExecutionPolicy Bypass -File scripts\run_experiments.ps1 -Resume   # continue an interrupted run

# Direct commands
py -3.14 -m experiments.run_matrix --sizes small medium large --workers 1 2 4 8 10 12 --reps 5 --out results
py -3.14 -m experiments.run_matrix --summarize-only --out results
py -3.14 -m experiments.plots --summary results/summary.csv --out results/plots
py -3.14 -m experiments.synthetic_site describe --preset large
py -3.14 verify.py --sizes small large --report results/verify_report.json
```

`run_matrix` refuses to overwrite an existing `raw_runs.csv`; pass `--resume` to continue it
or `--overwrite` to move it to `*.bak` first.

**Equivalence guarantees checked by `verify.py`:** level-BFS output is *exactly* equal to the
serial output (ids, depths, parents, content) for any p and schedule. The streaming
(Mercator) frontier is only *set*-equal (same URLs, same per-URL content), and only when
neither `--max-pages` nor `--depth` truncates the crawl; `verify.py` includes the two
counterexamples (different URL set when max-pages binds; different depth/parent for the same
URL) as explicit checks.

## Hybrid Pipeline: I/O Threads → CPU Parse Pool (`--parse-mode`)

| `--parse-mode` | Where parsing runs | Parallel parse on a GIL build? |
|---|---|---|
| `inline` *(default)* | inside the fetcher thread (original design) | no — BeautifulSoup tree building holds the GIL |
| `thread` | separate parse **thread** pool fed by a bounded queue | no on a GIL build; yes on a free-threaded build |
| `process` | one warm **ProcessPoolExecutor** (spawn) created once per run, fed by a bounded queue | yes — one GIL per process; costs pickling/IPC |

Flags (parallel crawler): `--parse-mode {inline,thread,process}`, `--parse-workers N`
(default = `--workers`), `--parse-queue-size Q` (default 32; fetchers block when it is
full = backpressure). `--stability-check` requires `--parse-mode inline`.

```powershell
py -3.14 -m crawler.parallel sample_urls.txt -w 8 --parse-mode process --parse-workers 8 -o results.csv
```

Per-page stage timings are attached to `task_finished` events (`fetch_ms`, `queue_wait_ms`,
`parse_ms`, `ipc_ms` = submit→result time minus in-worker parse time, `parse_worker`); the
pool start-up cost is reported in the `parse_pool_ready` event and in the benchmark's
`pool_startup_s` column. If a parse worker process dies, the run emits `parse_pool_failed`,
re-parses affected pages inline, and still completes with identical output.

**Cold vs warm pool start.** `hybrid-process` starts its pool inside the timed region
("cold", the honest end-to-end number, start-up also in `pool_startup_s`).
`hybrid-process-warm` starts and warms the pool just *before* the timer and passes it in
(`crawl_entries_parallel(..., parse_pool=pool)` with a pool from
`crawler.pipeline.start_parse_pool`); its start-up is recorded in `pool_prestart_s` and is not
part of `wall_s`. The caller owns such a pool and shuts it down.

```powershell
py -3.14 -m experiments.run_matrix --sizes small --variants seq hybrid-process hybrid-process-warm `
    --workers 1 2 4 8 10 12 --reps 5 --out results/pool_start
```

### Free-threaded CPython 3.14 (no GIL)

From the official docs — [Using Python on Windows](https://docs.python.org/3.14/using/windows.html)
("Installing free-threaded binaries") and the
[free-threading HOWTO](https://docs.python.org/3.14/howto/free-threading-python.html):

* Install with the Python install manager: `py install 3.14t` (tags with a `t` suffix are the
  free-threaded builds). The traditional python.org installer offers a
  "Download free-threaded binaries" option under *Customize installation*.
* Run it with `py -V:3.14t` (or `python3.14t.exe` when the global aliases directory is on `PATH`).
* `python -VV` / `sys.version` contain "free-threading build"; `sys._is_gil_enabled()` reports
  whether the GIL is actually disabled in the running process;
  `sysconfig.get_config_var("Py_GIL_DISABLED")` identifies the build.
* Importing a C extension not marked as free-threading-safe re-enables the GIL (with a warning).
  `crawler/parser_backend.py` therefore probes, before bs4 is imported, whether the installed
  lxml keeps the GIL disabled; if not, it uses bs4's pure-Python `html.parser` and blocks lxml
  for that process. Override with `CRAWLER_HTML_PARSER=lxml|html.parser`. The chosen backend
  and GIL status are recorded in `system_info.json` and in every benchmark row.
* The free-threaded build needs its own packages: `py -V:3.14t -m pip install -r requirements.txt`.

```powershell
py -V:3.14t -m pytest -q
py -3.14 -m experiments.gil_comparison --python "py -3.14" --python "py -V:3.14t" --out results/gil
```

`experiments/gil_comparison.py` compares, on a parse-heavy site (60 % ~200 KB, 40 % ~1 MB pages,
5 ms latency): `threads` (inline parse), `hybrid-thread`, and `hybrid-process`, each against its
own serial baseline, for every interpreter given. Because a free-threaded run may be forced onto
`html.parser`, the GIL interpreter is measured with **both** `lxml` and `html.parser`, so the GIL
effect can be read at equal backend.

## Architecture & Static vs. Dynamic Pages

- **Worker Isolation & Single-Writer Guarantee:** Workers never write to `results.csv`, `pages.jsonl`, `changes.csv`, `snapshots/`, or shared lists. Each worker owns a thread-local `requests.Session` (and, when rendering, a thread-local Playwright browser) and returns a single immutable `CrawlResult`. Only the **main thread** owns `visited`, builds each BFS level deterministically, manages snapshots, and writes all output files once at the end.
- **Static vs. Dynamic Pages:**
  - **Static:** All content is present in the server's initial HTML payload.
  - **Dynamic:** Content is built/hydrated by client-side JavaScript after load (`#root`, `#app`, `#__next`, `#__nuxt`) and/or changes over time. We detect `dynamic_suspected`, extract embedded JSON-LD/`__NEXT_DATA__`/`window.__INITIAL_STATE__` cheaply without a browser, and optionally fall back to Playwright (`--render auto`) capped by `--render-workers`.
- **Parser & GIL Honesty:** `common.py` uses `lxml` if installed, falling back to Python's built-in `html.parser`. HTML parsing is CPU-bound and serialized by CPython's GIL, so speedup on large HTML payloads is lower than on pure network-wait workloads (see uneven benchmark split below).

---

## Measured Benchmark Results

**Test Environment:** Python `3.14.7`, `Windows-11-10.0.26300-SP0`, `12th Gen Intel(R) Core(TM) i5-1245U` (`12` logical cores), `15.64 GiB` RAM. Speedup `S(p) = T_seq / T(p)`, efficiency `E(p) = S(p) / p`.

### Investigation of Earlier >100% Local Efficiency

An earlier version of `benchmark.py` recorded up to `9.23x` speedup on `8` workers (`115%–117%` efficiency). Profiling proved the root cause:
1. `BenchmarkHandler` originally sent `Connection: close`, disabling HTTP/1.1 persistent connections in `requests.Session` and forcing every request (plus `/robots.txt`) to churn new loopback TCP sockets and server threads (`~46ms/req` sequentially vs. `~32–36ms/req` with `keep-alive`), alongside cold first-run bias and fixed execution order.
2. Measuring `time.sleep(0.025)` over `50` trials yielded `mean = 25.75ms, std = 0.62ms`, **disproving** Windows timer quantization.
3. Switching `BenchmarkHandler` to HTTP/1.1 `keep-alive`, adding an untimed warm-up, and shuffling configuration order per repetition brought all multi-worker local efficiencies below `100%` (`62.87%–98.84%`).

### 1. Local Uniform vs. Live Internet Summary

| Metric (30 URLs) | Local Uniform (`0.03s` latency, 5 reps) | Live Internet (`--timeout 6`, 2 reps) |
| :--- | :--- | :--- |
| Sequential Avg Time | `1.1487s` (`±0.0101s`) | `86.4182s` (`±20.5136s`) |
| 4-Worker Speedup | `3.49x` (`87.35%` eff.) | `2.57x` (`64.30%` eff.) |
| 8-Worker Speedup | `6.39x` (`79.87%` eff.) | `2.68x` (`33.46%` eff.) |
| Transient Errors | `0.0 / 30` | `0.0–1.5 / 30` |

*Full tables are saved in [benchmark_results.csv](benchmark_results.csv) and [benchmark_live_results.csv](benchmark_live_results.csv).*

![Local Benchmark Plot](benchmark_plot.png)
![Live Benchmark Plot](benchmark_live_plot.png)

### 2. Uneven Page-Size Scheduling (`python benchmark.py --scenario uneven`, 40 URLs, 5 reps)

Workload: `80%` ~5 KB (`32` URLs), `15%` ~200 KB (`6` URLs), `5%` ~3 MB (`2` URLs near tail) at throttled local bandwidth.

| Schedule | Workers (`p`) | Avg Time (s) | Std Dev (s) | Speedup `S(p)` | Utilization | Imbalance | Avg Fetch (ms) | Avg Parse (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sequential | 1 | 5.1989 | 0.0687 | 1.00x | 99.8% | 1.00x | 2482.8 | 2529.8 |
| static-chunks | 2 | 4.2227 | 0.0867 | 1.23x | 65.8% | 1.52x | 2939.8 | 2503.2 |
| static-chunks | 4 | 3.9841 | 0.0680 | 1.30x | 38.4% | 2.60x | 3493.3 | 2481.2 |
| static-chunks | 8 | 3.1544 | 0.1401 | 1.65x | 35.4% | 2.81x | 5296.6 | 3421.7 |
| dynamic | 2 | 3.7240 | 0.0459 | 1.40x | 87.9% | 1.14x | 3896.7 | 2541.2 |
| dynamic | 4 | 3.3487 | 0.0699 | 1.55x | 58.0% | 1.72x | 4231.7 | 3410.3 |
| dynamic | 8 | 3.1575 | 0.1084 | 1.65x | 36.6% | 2.73x | 5912.9 | 3109.9 |
| **largest-first** | 2 | 3.8243 | 0.1894 | 1.36x | **99.6%** | **1.00x** | 2923.2 | 4398.8 |
| **largest-first** | **4** | **3.0303** | 0.0928 | **1.72x** | **64.7%** | **1.54x** | 3970.4 | 3711.3 |
| **largest-first** | 8 | **3.0823** | 0.1331 | **1.69x** | **42.1%** | **2.37x** | 5301.3 | 4795.6 |

### 3. Fetch vs. Parse Time Split & GIL Effect (Sequential Full Extraction)

| Page Size Class | Samples | Avg Fetch (ms) | Avg Parse (ms) | Parse Share |
| :--- | ---: | ---: | ---: | ---: |
| Small (~5 KB) | 160 | 14.84 | 9.23 | 38.4% |
| Medium (~200 KB) | 30 | 77.11 | 79.61 | 50.8% |
| Big (~3 MB) | 10 | 772.66 | 878.37 | 53.2% |

*Stretch evaluation:* Parsing `2 × 3 MB` HTML pages took `1.855s` with threads/sequential vs. `1.077s` in a warm `ProcessPoolExecutor(2)`, but **`1.835s`** in a cold Windows `spawn` `ProcessPoolExecutor(2)` (~`0.76s` process-spawn/IPC overhead). Because cold spawning negates the gain for small counts of large pages, `ProcessPoolExecutor` parsing was intentionally skipped.

![Uneven Benchmark Plot](benchmark_uneven_plot.png)

---

## Acknowledgements / References

1. **10elements/crawler** (`https://github.com/10elements/crawler`) — *License:* No `LICENSE` file or explicit license terms are present (`README.md` leaves `## License` blank); default copyright applies, and no code was copied or imported. Learned `ThreadPoolExecutor` setup and GIL concurrency tradeoffs.
2. **erikvanzijst Python crawler gist** (`https://gist.github.com/71fc21fb10b8a112b741b7c152cb6248`) — *License:* No `LICENSE` file or license header present; default copyright applies, and no code was copied or imported. Learned comparable `st.py`/`mt.py`/`mp.py` architecture and why thread-local `requests.Session` + worker return records avoid shared-state races.
3. **Academic & Technical References:** Cho & Garcia-Molina (*Parallel Crawlers*, WWW 2002), Heydon & Najork (*Mercator*, 1999), Python Standard Library docs (`concurrent.futures`, `urllib.robotparser`, `urllib.parse`, `difflib`, `csv`, `threading`, `time.perf_counter`), Requests docs, Beautiful Soup 4 docs, and Playwright Python docs.

## Corpus Analytics (Phase 3)

```powershell
py -3.14 -m analytics.corpus generate --docs small --out corpus.db     # or: import results\pages.jsonl
py -3.14 -m analytics dedup    --db corpus.db --workers 4 --scheme dynamic   # MinHash + LSH + union-find
py -3.14 -m analytics pagerank --db corpus.db --workers 4 --partition nnz
py -3.14 -m analytics search   "query words" --db corpus.db --workers 4 -k 10  # MapReduce TF-IDF
py -3.14 -m analytics.bench                                             # A3 matrix -> results\analytics\
```

`--workers 1` is the serial baseline. Sizes: small/medium/large = 5k/20k/50k documents
(PageRank: 200k/800k/2M-node generated graphs). Every parallel run is checked against
the serial result: identical clusters and postings, PageRank ranks within 1e-9.
Variants: `static`, `cyclic`, `dynamic` partitioning for MinHash and TF-IDF; `rows` vs
`nnz` row blocks for PageRank. Each raw row records imbalance = max(busy)/mean(busy) − 1.

## Intra-page Divide and Conquer (Phase 4)

```powershell
py -3.14 -m crawler.parallel urls.txt -w 8 --parse-mode process --split-min-bytes 65536 [--split-max-chunks 4]
py -3.14 -m experiments.intrapage_crossover            # crossover by page size -> results\intrapage\
```

Pages of at least `--split-min-bytes` are cut (only between children of plain block containers such as
div/main/section/ul) into up to `--split-max-chunks` fragments (default `--parse-workers`). The fragments
are parsed in the parse pool and merged in document order (`crawler/intrapage.py`). The output is the
same as a whole-page parse; this is tested in `tests/test_intrapage.py` and checked on every run of the
crossover experiment. The option needs `--parse-mode thread` or `process`.

## OpenMP and MPI Parts (`hpc/`)

Techniques from course Labs 1-10 applied (Lab 11, CUDA, is skipped: no NVIDIA GPU) to the crawled corpus. The concept-by-concept map is in
[docs/LAB_COVERAGE.md](docs/LAB_COVERAGE.md).

Setup (Windows PowerShell). A separate environment keeps the packages used by the Assignment 3
benchmark unchanged:

```powershell
py -3.14 -m venv "$HOME\.venvs\pdc-labs"
& "$HOME\.venvs\pdc-labs\Scripts\python.exe" -m pip install -r requirements-labs.txt
py -3.14 -m hpc.envcheck        # what can this machine run?
```

OpenMP needs gcc, either on PATH or inside WSL (`sudo apt install build-essential`).

```powershell
# OpenMP: all tools, or one of selftest team stats schedule sync index pipeline diff budget
py -3.14 -m hpc.native --cmd all --docs 2000 --threads 1 2 4 8
py -3.14 -m hpc.native --cmd schedule --threads 8

# MPI: hpc.mpirun finds mpiexec and the environment above
py -3.14 -m hpc.mpirun -n 4 hpc.mpi_pagerank --nodes 200000          # add --weak for weak scaling
py -3.14 -m hpc.mpirun -n 4 hpc.mpi_plan --pages 100000
py -3.14 -m hpc.mpirun -n 4 hpc.mpi_crawl sample_urls.txt --output results.csv
py -3.14 -m hpc.mpirun -n 4 hpc.mpi_crawl sample_urls.txt --mode master --output results.csv
py -3.14 -m hpc.mpirun -n 4 hpc.mpi_deadlock --order unsafe --synchronous   # deadlocks on purpose, then aborts

# Measurements -> results/labs/*.csv, and tests
py -3.14 -m experiments.lab_bench
py -3.14 -m pytest -q tests/test_hpc.py
```

## Final Project (steps 1-8, 10)

Install (core plus the dashboard; Playwright is optional):

```bash
pip install -r requirements.txt -r requirements-dashboard.txt
pip install -r requirements-render.txt && playwright install chromium   # optional, browser rendering
```

Reproduce every result (long, run on mains power), or pick steps, or just print the commands:

```bash
py -3.14 scripts/reproduce_all.py
py -3.14 scripts/reproduce_all.py --only 3 7a
py -3.14 scripts/reproduce_all.py --list
```

| step | what | output |
|---|---|---|
| 1 | cold vs warm parse pool | `results/pool_start/` |
| 2 | per-page router: fixed vs static vs adaptive (`--route`) | `results/router/` |
| 3 | backpressure: queue size x fetch/parse mix | `results/backpressure/` |
| 4 | lxml vs html.parser agreement, GIL comparison | `results/parsers/`, `results/gil/` |
| 5 | intra-page split by page structure | `results/intrapage_structure/` |
| 6 | dynamic content: plain vs embedded JSON vs browser | `results/dynamic/` |
| 7 | PageRank / TF-IDF / MinHash scaling, PageRank on the crawled graph | `results/analytics_final/`, `results/pagerank_crawl/` |
| 8 | dashboard streaming overhead | `results/dashboard_overhead/` |

Router on the command line (needs a parse pool):

```bash
py -3.14 -m crawler.parallel sample_urls.txt --parse-mode process --parse-workers 4 --route adaptive
```

### Dashboard

```bash
py -3.14 -m dashboard.app        # open http://127.0.0.1:8000
```

Launch a crawl of a local synthetic site (tiny/small/medium), watch it live (per-worker timeline, pages per route, pages finished over time, politeness delays), browse any `results/*/summary.csv`, and filter the pages of the last crawl. Chart.js loads from a CDN; there is no build step. Everything runs offline on 127.0.0.1.
