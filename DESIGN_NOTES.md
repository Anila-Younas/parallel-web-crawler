# Design Notes — Answering Professor Review Concerns (CSC-440)

## 1. How Every Page Is Read in Parallel & What Data We Extract

Instead of only fetching titles and link counts, every page is streamed and parsed in parallel across `ThreadPoolExecutor` workers (capped at `<= 8` workers), each using its own `threading.local()` `requests.Session` for thread-safe HTTP keep-alive connection pooling:

- **Per-page extraction (`crawler/common.py`):** Each worker extracts `final_url` (after redirects), `status`, `content_type`, `title`, `meta_description`, `canonical_url`, `html_lang`, `h1`/`h2`/`h3` heading lists, cleaned visible text (`<script>`, `<style>`, `<noscript>` removed), `word_count`, full `links` (`{url, text, internal}`), `images` (`{src, alt}`), `page_size_bytes`, `truncated`, `content_hash` (SHA-256 of normalized text), `page_type`, `fetch_ms`, `parse_ms`, `worker` thread name, `crawled_at` (UTC ISO), `depth`, `parent_url`, `etag`, `last_modified`, `change_status`, and `volatile`.
- **Real crawling (level-by-level BFS):** With `--depth > 0`, the crawler runs deterministic breadth-first search (`--max-pages`, `--same-domain`, `--max-per-host`). Workers **never** write to files or mutate shared state; they return immutable `CrawlResult` objects. Only the **main thread** owns the `visited` set, builds the next frontier sorted by `(depth, discovery order)`, and writes `results.csv` (scalar summary) and `pages.jsonl` (full records) once at the end.

## 2. Static vs. Dynamic Pages & Handling Changing Information

- **Definitions:** A **static** page delivers its content directly in the initial server HTML. A **dynamic** page constructs or mutates its DOM via client-side JavaScript after load, and/or changes its content over time.
- **Two-tier dynamic handling:**
  1. Pages with short visible text (`< 200` chars) and JS/SPA markers (`<script>`, empty `#root`/`#app`/`#__next`/`#__nuxt`, or `"enable JavaScript"` `<noscript>`) are flagged `dynamic_suspected`.
  2. **Cheap fix first:** Embedded JSON state (`application/ld+json`, `__NEXT_DATA__`, `window.__INITIAL_STATE__`) is parsed directly without launching a browser.
  3. **Browser fallback (`--render {off,auto,always}`):** When Playwright is installed, per-thread Chromium instances (`threading.local()`, concurrency bounded by `--render-workers` semaphore) wait for `networkidle` and 500 ms DOM text stability before re-extracting (`page_type=dynamic_rendered`). If Playwright is absent, the crawler emits one warning and keeps `dynamic_suspected` without crashing.
- **Handling changing information & honest limits:**
  - `content_hash` is computed after stripping timestamps, dates, times, CSRF/nonces, session IDs, and view counters (`crawler/snapshots.py`), preventing noisy false positives.
  - `--snapshot-dir` stores previous hashes/ETags/`Last-Modified`, issues conditional GETs (`If-None-Match` / `If-Modified-Since`) so `304` responses skip body downloads (`change_status=unchanged`), and writes `changes.csv` with `difflib` line counts.
  - `--stability-check` re-fetches ~1 s later to flag `volatile=true` pages whose normalized content changes on its own; `--monitor-runs N --monitor-interval S` tracks changes over repeated runs.
  - **Honest limitations:** Any crawl remains a point-in-time snapshot between runs, and full headless browser rendering adds seconds of CPU/memory overhead per page compared to raw HTTP fetching.

## 3. Handling Uneven Page Sizes (Cap, Deadline, Scheduling, & Measured Results)

- **Streaming cap & total deadline:** Responses stream via `requests.get(..., stream=True)` and `raw.read1()`, stopping at `--max-bytes` (default `2 MiB`, setting `truncated=true`) and enforcing a total per-request wall-clock deadline (`timeout`) so `/huge` (50 MB) streams stay bounded in memory and `/slow-drip` servers cannot stall a worker indefinitely.
- **Scheduling (`--schedule {static-chunks,dynamic,largest-first}`):** On a realistic mixed workload (`40` local pages: `80%` ~5 KB, `15%` ~200 KB, `5%` ~3 MB at throttled bandwidth, `5` reps, sequential baseline `5.1989s`):
  - At `p = 4`: `static-chunks` took `3.9841s` (`1.30x`, `38.4%` util, `2.60x` imbalance); `dynamic` took `3.3487s` (`1.55x`, `58.0%` util, `1.72x` imbalance); **`largest-first` (LPT)** achieved **`3.0303s` (`1.72x`, `64.7%` util, `1.54x` imbalance)** by starting the `3 MB` pages early.
  - At `p = 8`: `largest-first` reached `3.0823s` (`1.69x`, `2.37x` imbalance) vs `dynamic` `3.1575s` (`1.65x`, `2.73x` imbalance) and `static-chunks` `3.1544s` (`1.65x`, `2.81x` imbalance).
- **GIL impact & ProcessPool evaluation:** Sequential fetch vs. parse split showed parsing takes `9.23ms` (`38.4%`) on ~5 KB pages, `79.61ms` (`50.8%`) on ~200 KB pages, and **`878.37ms` (`53.2%`) on ~3 MB pages**. Because Python HTML parsing (`html.parser`) is CPU-bound under the GIL, total speedup caps around `~1.7x` on uneven heavy-HTML mixes. Offloading `2 × 3 MB` parses to a *warm* `ProcessPoolExecutor(2)` cut parse time from `1.855s` to `1.077s`, but a *cold* Windows `spawn` `ProcessPoolExecutor(2)` took `1.835s` (~0.76s spawn/IPC overhead), so process-pool parsing was intentionally skipped.

## Phase 3 analytics: synchronization notes
- Coordinator owns all SharedMemory blocks (create/unlink); workers attach and return results, writing only disjoint slices (PageRank x'[lo:hi], partial[wid]).
- MinHash: map (signatures) in a process pool; LSH banding + union-find in the coordinator (serial fraction).
- TF-IDF: map → coordinator shuffle by crc32(term) % R → R reducers → coordinator sums per-doc squared-weight partials (reduction, fixed order).
- PageRank: two barriers per iteration (A: contrib/dangling published, B: blocks + partial L1 written); coordinator sums partials and decides stop. Every party calls each barrier the same number of times → no deadlock; a failing worker aborts the barrier → RuntimeError in the coordinator.
- Equality: bincount sums each row in the same edge order as the serial code, so ranks are identical; TF-IDF norms differ only by summation order (checked at 1e-12 relative).

## Phase 4 intra-page divide and conquer: synchronization notes
- The dispatcher thread decodes and scans the page (one linear regex pass). It then submits k fragment tasks while holding the page's single parse slot.
- A per-page countdown (lock + counter) runs in the future callbacks. The last fragment to finish merges the parts and releases the slot. Merging happens in the coordinator-side callback; workers only return immutable PageParts.
- If the merged visible text is shorter than 200 characters, the page is re-parsed whole on a fetch thread (the dynamic-page heuristic needs the full DOM). A BrokenProcessPool triggers the same fallback as whole-page parsing.

## A3 benchmark observations (2026-12-20 run)

Numbers: `results/summary.csv` (means of 5 runs) and column means from `results/raw_runs.csv`.
"Likely" marks an interpretation that was not measured separately.

**Threads vs hybrid-process (best mean speedup)**

| size | T_seq (s) | threads | hybrid-process |
|---|---|---|---|
| small | 4.34 | 2.10x (p=8) | 1.47x (p=4) |
| medium | 22.60 | 1.73x (p=4) | 3.67x (p=8) |
| large | 65.73 | 1.89x (p=4) | 6.40x (p=8) |

- Small: threads win. Hybrid pool start-up is 0.59 s of 2.95 s at p=4 and 1.15 s of 3.44 s at p=12.
- Parsing is 40% / 42% / 42% of serial time (small / medium / large), which the GIL serializes under threads.
- Large threads: summed parse time grows from 27.8 s (p=1) to 305.1 s (p=12); likely mostly threads waiting for the GIL.

**p is not the same resource count in both variants**

- Hybrid uses p fetch threads AND p parse processes. This is why E > 1 (large p=1: 1.55, p=2: 1.45, p=4: 1.12); it is not true superlinear speedup.
- Divided by 2p instead, large hybrid efficiency is 0.77, 0.72, 0.56, 0.40 for p=1, 2, 4, 8.

**Where efficiency drops**

- Threads, large: 0.77 (p=2), 0.47 (p=4), 0.22 (p=8), 0.14 (p=12). T(p) gets worse after p=4: 34.8 s to 39.7 s at p=12.
- Hybrid, large: 1.12 (p=4), 0.80 (p=8), 0.48 (p=12). T(p) stops improving after p=8.
- Hybrid, large: summed parse time rises from 27.4 s (p=1) to 72.4 s (p=12); likely contention for 10 physical cores.

**Karp-Flatt e(p), p=2 to p=12**

| size | threads | hybrid-process |
|---|---|---|
| small | 0.33 to 0.44 | 0.48 to 0.77 |
| medium | 0.36 to 0.56 | -0.18 to 0.22 |
| large | 0.29 to 0.57 | -0.31 to 0.10 |

- e rises with p overall, so overhead grows with p; it is not a fixed serial fraction.
- Negative hybrid values come from counting p instead of 2p; they do not mean a negative serial part.
- Hybrid e falls as input grows: start-up cost is spread over more work.

**Oddities**

- Large hybrid p=10: 9.1 to 13.1 s (CV 0.19); p=12: 9.0 to 13.7 s (CV 0.18). The p=8/10/12 means differ by less than these spreads, so "p=8 is best" is weak.
- Medium threads: rep 1 is the slowest at every p >= 2 (p=4: 17.5 s, then 11.7 to 12.4 s). Cause unknown; all reps kept.
- Serial is stable (CV at most 0.006), so the spread is in the parallel runs.
- The Amdahl fit is poor for large hybrid: f=0.022 predicts 9.68x at p=12, measured 5.80x. The model has no overhead term and forces S(1)=1.
- The test server runs on the same laptop and competes for the same cores.

## Lab techniques: observations and synchronization (hpc/, 2026-12-20)
Numbers: `results/labs/*.csv`, on battery, OpenMP in WSL. "Likely" = not measured separately.

- **Scheduling (8 threads, uneven pages):** static 2.96x with imbalance 0.93; dynamic,8 5.15x with 0.01; guided,4 3.41x with 0.64. Page length varies by host and hosts are contiguous, so the first large static or guided blocks are uneven.
- **Synchronization (8 threads, 841,676 updates):** race lost up to 74% of updates (lowest 221,659). Critical 0.345 s, lock 0.326 s, atomic 0.062 s, reduction 0.012 s; serial 0.057 s. Only reduction beats serial.
- **Nested edit distance:** 2x2, 2x4 and 4x2 give 1.2-2.0x. 4x4 = 16 threads on 12 logical CPUs takes 3.5-4.3 s against 0.23-0.27 s serial: every anti-diagonal ends in a barrier, and descheduled threads hold up the rest. One thread per page pair is best (3.93x at 8).
- **Backtracking (8 threads):** static 1.67x, dynamic,1 5.19x. Branches are very uneven. The best value is shared: atomic read, critical check-and-write.
- **MPI PageRank (800k nodes):** 1.10x at P=2, 1.11x at P=4, 0.85x at P=8. Communication is only 16-18% of the time at P=4 and 8; the rest likely comes from memory bandwidth, since all ranks share one laptop's RAM.
- **MPI merge sort (1M pages):** slower than serial at every P. At P=8 the local sort drops to 0.013 s but the root merge is 0.417 of 0.441 s. The merge is Python code against NumPy's compiled sort.
- **MPI crawl (small site):** mean 5.28 s serial, 3.36 s with 4 processes, 3.09 s with 4 processes x 2 threads, 3.72 s with a master and 4 workers (the master fetches nothing).

Synchronization:
- MPI ranks share no memory. A URL belongs to exactly one rank (hash of its host), so two ranks never fetch the same page and per-host delay needs no messages.
- Stop decisions use Allreduce, so all ranks leave the loop in the same iteration. Link exchange is a collective or Sendrecv: no circular wait.
- Only rank 0 writes files. OpenMP threads write disjoint slots, or use a reduction, atomic or critical.

## Step 1: cold vs warm parse-pool start (2026-12-21, small input)
Numbers: `results/pool_start/summary.csv` and `raw_runs.csv`, means of 5 runs, mains power. T_seq = 4.38 s.

| p | cold mean (s) | cold S | start-up inside (s) | warm mean (s) | warm S | start-up before timer (s) |
|---|---|---|---|---|---|---|
| 1 | 4.24 | 1.03 | 0.40 | 3.74 | 1.17 | 0.40 |
| 2 | 3.40 | 1.29 | 0.49 | 2.74 | 1.60 | 0.44 |
| 4 | 2.98 | 1.47 | 0.56 | 2.26 | 1.94 | 0.57 |
| 8 | 3.14 | 1.39 | 0.83 | 2.09 | 2.10 | 0.89 |
| 12 | 3.41 | 1.28 | 1.09 | 2.04 | 2.15 | 1.22 |

- Start-up grows with p (0.40 s at p=1 to about 1.1-1.2 s at p=12): one spawned process per worker, each importing bs4/lxml.
- Cold stops improving after p=4; warm keeps improving slowly up to p=12 (2.15x). On the small input, the cold curve's drop after p=4 is mostly start-up cost.
- Warm saves a little more than the measured start-up at high p (p=12: 1.38 s saved vs 1.09 s start-up). Likely cause: freshly spawned processes are still slow for their first jobs (caches, page faults); not measured separately.
- Warm at p=8-12 (2.04-2.09 s) is about the same as threads on the A3 small run (2.07 s at p=8, different day), so with start-up removed the process route no longer loses on small inputs.
- Synchronization: unchanged. A pre-started pool is owned by the caller (`start_parse_pool`); the pipeline only submits to it and never shuts it down. One crawl at a time per pool; a pool that broke during a crawl must not be reused.

## Step 2: per-page router (2026-12-21, small input, results/router)
Fixed = every page to the process pool (`hybrid-process`); static = one 32 KB threshold; adaptive = `crawler/router.py`. Means of 5 runs, T_seq = 5.02 s.

| p | fixed S | static S | adaptive S | adaptive util / imbalance | peak RSS fixed / adaptive (MB) |
|---|---|---|---|---|---|
| 2 | 1.38 | 1.31 | 1.33 | 0.79 / 1.21 | 317 / 319 |
| 4 | 1.46 | 1.42 | 1.35 | 0.39 / 1.75 | 438 / 411 |
| 8 | 1.29 | 1.35 | 1.38 | 0.22 / 2.01 | 655 / 649 |
| 12 | 1.11 | 1.22 | 1.31 | 0.15 / 2.31 | 882 / 876 |

- Routes (45 pages): static inline 32 / pool 7; adaptive inline 31 / pool 5 / split 2 / render 1.
- Adaptive does not win overall: it is best at p >= 8 but worst at p = 4. Its gain at high p is likely from fewer pages queued for a cold, oversubscribed pool. Not supported on this input: "adaptive beats fixed at every p".
- Utilization/imbalance are of the fetch threads (inline parsing counts as fetch-thread busy time). Peak RSS is about the same for all three; it is dominated by the p spawned processes.
- Synchronization: routing runs in the fetch thread on that page's bytes only (pure function); route counts are under the existing stats lock. A routing error is set on the page's Future so the coordinator never waits forever.

## Step 3: backpressure

The fetch -> parse queue is a bounded `queue.Queue`. Fetch threads `put()` and block when it is full; the time spent blocked and the deepest queue seen are recorded under the stats lock (`put_blocked_ms`, `max_queue_depth`). Medium site, 3 reps, `results/backpressure/summary.csv`:

| fetch x parse | queue | wall s | blocked s | max depth | peak RSS MB |
|---|---|---|---|---|---|
| 8x2 | 1 | 9.20 | 38.3 | 1 | 503 |
| 8x2 | 32 | 8.41 | 13.4 | 32 | 525 |
| 8x2 | unbounded | 8.35 | 0.0 | 79 | 532 |
| 8x8 | 1 | 6.56 | 1.6 | 1 | 964 |
| 8x8 | unbounded | 6.60 | 0.0 | 17 | 948 |

When parsing is the bottleneck (8x2), a small queue makes fetch threads wait and costs about 10% wall time; a big queue removes the wait but holds more pages in memory. With enough parsers (8x8) the queue size makes no measurable difference. Memory is set mainly by the number of parse processes, not by the queue.

## Step 4: parser backends and the GIL

100 CPU-heavy pages, Python 3.14.7 with the GIL, 3 reps (`results/gil/summary.csv`). Speedup over the sequential crawler with the same parser:

| variant | parser | p=2 | p=4 | p=8 |
|---|---|---|---|---|
| threads | lxml | 0.92 | 0.81 | 0.77 |
| threads | html.parser | 1.03 | 1.02 | 1.01 |
| hybrid-thread | lxml | 0.92 | 0.77 | 0.73 |
| hybrid-process | lxml | 1.52 | 2.03 | 2.47 |
| hybrid-process | html.parser | 1.52 | 2.04 | 2.44 |

Parsing holds the GIL, so threads give no speedup; with lxml they are slower than sequential (contention between threads). Only separate processes scale; the Amdahl fit gives a serial fraction of about 0.32 for hybrid-process. The two parsers produce identical extracted fields on the synthetic site (`results/parsers/agreement.json`). Free-threaded 3.14t was not measured (not installed).

## Step 5: intra-page splitting depends on page structure

One large page cut at safe points and parsed in 4 chunks vs parsed whole (3 reps, `results/intrapage_structure/summary.csv`). Split result was equal to the whole-page result in every run.

| shape | safe cuts (2 MB) | split speedup 128 KB | 512 KB | 2 MB |
|---|---|---|---|---|
| sections | 7,656 | 1.31 | 1.44 | 1.48 |
| few-large | 5,524 | 0.93 | 1.25 | 1.30 |
| deep (30 nested divs) | 135,718 | 1.79 | 1.91 | 1.69 |
| table (one big table) | 1 | 0.97 | 0.96 | 0.94 |

A page that is one table has no safe cut, so it stays one chunk and only pays the check (about 5% slower). Small pages lose to the fixed cost of the pool. This is why the router only splits pages of at least 1 MB that have at least 8 safe cuts (`DEFAULT_SPLIT_MIN_BYTES`, `DEFAULT_SPLIT_MIN_CUTS`); everything else goes to the normal pool.

## Step 6: dynamic content

Local site with five page types, each holding 20 items once fully loaded (`experiments/dynamic_site.py`). Completeness = share of item names in the text plus item links found (3 reps, `results/dynamic/summary.csv`):

| page type | plain HTML | + embedded JSON | browser render |
|---|---|---|---|
| static | 1.00 | 1.00 | not measured |
| react (state in `window.__INITIAL_STATE__`) | 0.00 | 0.50 (names, no links) | not measured |
| ajax (loaded from /api/items) | 0.00 | 0.00 | not measured |
| delayed (setTimeout 1.5 s) | 0.00 | 0.00 | not measured |
| infinite scroll (5 of 20 in HTML) | 0.25 | 0.25 | not measured |

Plain and embedded both cost about 10-20 ms per page here. Reading JSON state rescues the text of React-style pages for free, but AJAX, delayed and scroll content need a browser. That is why the router sends only pages that look like an empty app shell to `render`, and everything else stays on the cheap path. CPU times are at Windows timer resolution (about 15.6 ms), so they are only rough. The browser column needs Playwright, which is not installed on this laptop.

## Step 7: corpus analytics scaling

`results/analytics_final/` (small and medium, p = 1, 2, 4, 8, 3 reps, every parallel result verified against serial). Speedup at p = 8 over the serial version, best variant:

| suite | small | medium | serial medium |
|---|---|---|---|
| PageRank (nnz partition) | 1.97 | 2.30 | 2.13 s, 27 iterations |
| PageRank (row partition) | 1.55 | 1.77 | |
| MinHash (dynamic / cyclic) | 1.88 | 1.69 | 9.0 s |
| TF-IDF (static) | 0.99 | 0.93 | 4.98 s |

PageRank medium, mean seconds per run (27 iterations): nnz p=8 compute 0.64, coordinator 0.14, sync 0.29; rows p=8 compute 0.53, sync 0.68. Splitting by non-zeros balances the work, so workers wait less at the per-iteration barrier, and nnz beats rows. TF-IDF does not beat serial at this size: the map stage speeds up, but the document-frequency reduction (stage 2) stays at 2.4-3.9 s, about as long as the whole serial run. Its Karp-Flatt value stays above 1, which means the parallel overhead grows with p.

PageRank on the graph the crawler really collected (`results/pagerank_crawl/`, medium site): 235 pages and 1,580 links. Serial takes 0.5 ms; parallel takes 4-21 ms (S = 0.03-0.12), and nearly all of that is synchronization. A crawl-sized graph is far too small to parallelize; the parallel version only pays off on the 200k-800k node synthetic graphs.

## Step 8: dashboard

`dashboard/app.py` (FastAPI) plus one HTML page (Chart.js and vis-network from a CDN). The crawl runs in one background thread. Crawler threads call `EventBridge.publish`, which only does `put_nowait` into one bounded `queue.Queue` per browser tab. A full queue drops the event (counted in `dropped`) instead of blocking a crawler thread. The SSE handler drains its own queue. The finished results list is swapped in once under `_lock`. Official benchmarks never run with the dashboard; its cost is measured separately in `experiments/dashboard_overhead.py`: small site, 8 workers, 3 reps, 2.198 s with streaming off vs 2.210 s on (+0.5%, within noise; `results/dashboard_overhead/`).

## Ideas taken from each Assignment 2 system

| system | idea | where |
|---|---|---|
| Mercator | URL as independent task; host-split streaming frontier with per-host queues | `crawler/frontier.py` |
| Apache Nutch | level-by-level (batch) generate/fetch/update cycle | level-BFS mode, `--frontier level` |
| StormCrawler | streaming pipeline with bounded queues between stages; status per URL | `crawler/pipeline.py`, `status`/`error` columns |
| UbiCrawler | each host has exactly one owner, so politeness needs no cross-worker agreement | one back queue per host in `MercatorFrontier`, owned by the coordinator (no hash partitioning across machines, since MPI was skipped) |
| Scrapy Cluster | per-host politeness and adaptive throttling; retries recorded in output | `crawler/autothrottle.py`, `--retries` |

A2 idea 6 (no Kafka/Redis/cluster at this scale) is kept: everything is one machine, threads plus processes. MPI was skipped.

## Design changes since Assignment 1 and why

- A1: one ThreadPoolExecutor fetched and parsed each URL. Parsing holds the GIL, so threads did not scale for CPU work (step 4 table). Now fetch threads feed a bounded queue into a process pool.
- The process pool can be started before the timed crawl (step 1), because start-up cost alone took most of the gain on a small crawl.
- A single fixed path for all pages became a per-page router (step 2): small pages stay inline, big ones go to the pool, very big splittable ones are split, app shells go to the browser.
- Level BFS gained a streaming (Mercator-style) frontier, so a slow page no longer stalls a whole level at the barrier.
- Output writing, `visited` and the frontier stayed in the coordinator, as in A1.

## CCP mapping

- Conflicting requirements: speed vs politeness (per-host delay, AutoThrottle); throughput vs memory (queue size, step 3; process count sets RSS); completeness vs cost on dynamic pages (step 6); correctness vs splitting (only safe cut points, step 5).
- Depth of analysis: speedup, efficiency, Karp-Flatt and Amdahl fits; compute vs sync time per PageRank iteration; blocked time on the queue; utilization and imbalance per run.
- Interdependence: fetch rate, queue size, parse pool size and page mix interact (8x2 vs 8x8 in step 3); the router depends on step 5 measurements for its thresholds.
- Uncommon issues: GIL makes threaded parsing slower than sequential with lxml; pool start-up cost; pages with no safe cut point; JS-only content; noisy laptop timings (mains vs battery).

## Course concept per part

| part | concept |
|---|---|
| ThreadPoolExecutor fetchers | task parallelism, I/O overlap |
| bounded queue fetch -> parse | producer-consumer, backpressure, pipelining |
| level BFS | bulk-synchronous rounds with a barrier |
| streaming frontier, per-host semaphores | dynamic scheduling, mutual exclusion |
| process parse pool | data parallelism across processes, IPC cost, GIL |
| intra-page split | divide and conquer, domain decomposition |
| PageRank on shared memory | iterative data parallelism, barrier per iteration, reduction |
| TF-IDF document frequency | map-reduce, reduction |
| MinHash/LSH dedup | embarrassingly parallel signatures, then grouping |
| metrics | Amdahl, Karp-Flatt, efficiency, load imbalance |

## Why there are no races or deadlocks

- Ownership: only the coordinator thread touches `visited`, the frontier and every output file. Workers get inputs and return immutable `CrawlResult`s through futures.
- Shared counters (route counts, blocked time, queue depth) are updated only under `_stats_lock`; the event emitter copies its subscriber list under its lock and calls callbacks outside it.
- Queues are bounded. Fetch threads `put(timeout=...)` in a loop that re-checks the stop flag, so a dead consumer cannot hang them forever. The dashboard bridge never blocks (`put_nowait`).
- `HostRateLimiter` reserves the next time slot for a host under one short lock and sleeps outside it, so no thread sleeps while holding a lock, and there is only one lock (no lock-ordering cycle). Parse-pool slots are released in `finally`.
- Every worker error is set on the page's future (`set_exception`), so the coordinator never waits on a future that will never finish (the step 2 hang was exactly this bug, now fixed and covered by tests).
- Parallel results are checked against the sequential crawl on every benchmark run (`verified` column).

## Known limitations

- Timings are from one laptop with the GIL build only; free-threaded 3.14t, GPU and MPI were not measured.
- All experiments use local synthetic sites, so network latency and real messy HTML are not represented (parser agreement covers well-formed HTML only).
- Browser rendering was not measured because Playwright is not installed.
- 3 repetitions for steps 3-8; small differences (under about 5%) are within noise.
- Windows CPU times have about 15.6 ms resolution.
