# Parallel Web Crawling Using Python Multithreading

**Course Project — CSC-440 Parallel and Distributed Computing**  
*Department of Computer Science, Namal University Mianwali (Batch 2023–27, 7th Semester)*  
**Team:** Anila Younas (`NUM-BSCS-2023-05`), Shehr Bano (`NUM-BSCS-2023-11`), M. Shariq Khan (`NUM-BSCS-2023-39`)  
**Instructor:** Dr. Muzamil Ahmed

---

## Overview

This repository implements the complete software artifact for Assignments 1 and 2 (*Parallel Web Crawling Using Python Multithreading: A Performance-Oriented Study of Concurrent URL Fetching*): a **sequential baseline** crawler and a **shared-memory multithreaded** crawler using Python's `concurrent.futures.ThreadPoolExecutor`, sharing identical URL preprocessing, HTML extraction rules, timeouts, `robots.txt` compliance, polite per-host scheduling, optional bounded retries, and CSV output format.

---

## Project Structure

```text
.
├── crawler/
│   ├── __init__.py               # Package exports (lazy runner exports for clean -m execution)
│   ├── common.py                 # URL validation/loading, robots.txt cache, rate limiter, fetch, HTML extraction, CSV writer
│   ├── sequential.py             # Sequential baseline crawler and CLI
│   └── parallel.py               # ThreadPoolExecutor parallel crawler and CLI
├── tests/
│   ├── __init__.py
│   ├── conftest.py               # Local multithreaded HTTP test server fixture
│   ├── test_crawler.py           # Equivalence, ordering, error, robots.txt, and retry tests (9 tests)
│   └── test_benchmark.py         # Offline benchmark CLI parsing, size-skipping, and output-path tests (3 tests)
├── benchmark.py                  # Local & live benchmark suite + CSV/JSON/plot generator
├── benchmark_results.csv         # Local benchmark metrics
├── benchmark_system_info.json
├── benchmark_plot.png
├── benchmark_live_results.csv    # Live-internet benchmark metrics
├── benchmark_live_system_info.json
├── benchmark_live_plot.png
├── sample_urls.txt               # 121 verified public URLs across 121 distinct domains
├── sample_results_seq.csv        # Sample sequential crawl output (first 30 URLs of sample_urls.txt)
├── sample_results_par.csv        # Sample 4-worker parallel crawl output (first 30 URLs of sample_urls.txt)
├── requirements.txt
└── .gitignore                    # Excludes references/, caches, and results.csv (keeps sample_results_*.csv)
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

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. *(Optional)* To inspect the read-only study references locally (already excluded by `.gitignore`):

   ```bash
   git clone https://github.com/10elements/crawler references/10elements-crawler
   git clone https://gist.github.com/71fc21fb10b8a112b741b7c152cb6248.git references/erikvanzijst-gist
   ```

---

## Usage

### 1. Sequential Crawler

```bash
python -m crawler.sequential sample_urls.txt -o results.csv
```

Options:
- `-o`, `--output`: Output CSV path (default: `results.csv`)
- `-t`, `--timeout`: Per-request timeout in seconds (default: `10.0`)
- `-d`, `--delay`: Minimum polite delay per host in seconds (default: `0.1`)
- `-r`, `--retries`: Maximum retries for transient network errors or `429`/`5xx` responses (default: `0`)
- `--no-robots`: Disable `robots.txt` checks (enabled by default)

### 2. Parallel Crawler

```bash
python -m crawler.parallel sample_urls.txt -w 4 -o results.csv
```

Additional option:
- `-w`, `--workers`: Number of `ThreadPoolExecutor` worker threads (default: `4`)

### 3. Input, Sample Outputs & Output Specification

- **Input ([sample_urls.txt](sample_urls.txt))**: Contains `121` distinct, verified public HTTPS URLs spread across `121` distinct domains (`1` URL per domain) so per-host rate limiting does not serialize parallel workers. Empty lines are stripped/ignored, duplicates are removed in `O(N)` while preserving first-seen order, and each unique entry receives a stable 1-based `id`.
- **Output (`results.csv`)**: One row per unique URL, strictly in input order, with columns:
  `id, url, title, status, link_count, fetch_duration, error`
- **Sample Live Outputs**: [sample_results_seq.csv](sample_results_seq.csv) (sequential) and [sample_results_par.csv](sample_results_par.csv) (`4` workers) were generated on the first `30` URLs of `sample_urls.txt` (`30/30` succeeded in both: `174.042s` sequential vs. `78.628s` parallel). *Note: live websites update continuously, so `title`, `link_count`, and `fetch_duration` can differ slightly between runs.*
- **No recursive crawling**: Only the target page is fetched and its `<a href="...">` links are counted.
- **Error resilience**: Invalid URLs, `robots.txt` disallowances, timeouts, connection errors, HTTP 4xx/5xx responses, and non-HTML MIME types produce a row with a descriptive `error` message without stopping the crawl.

### 4. Tests

Run the offline automated test suite (spins up a local `ThreadingHTTPServer`; requires no internet):

```bash
python -m pytest -v
```

---

## Design Explanation (Aligned with Assignments 1 & 2)

1. **Task Parallelism & Shared-Memory Scope (`crawler/parallel.py`)**:
   For workloads of `10–100` URLs, single-machine shared-memory multithreading avoids the coordination overhead of distributed frameworks (Kafka/Redis). Each URL is submitted as an independent task to `ThreadPoolExecutor`.

2. **Worker Isolation & Single-Writer CSV Output**:
   Worker threads never write to `results.csv` and never mutate shared output lists. Each worker returns one immutable `CrawlResult` dataclass via its `Future`. The main thread collects completed futures via `as_completed()`, places each record at its original input index, and writes `results.csv` once at the end.

3. **Thread-Safe HTTP Sessions, `robots.txt`, and Host-Based Politeness (`crawler/common.py`)**:
   - **Thread-local `requests.Session`**: Each worker thread lazily creates and reuses a `threading.local()` session for HTTP keep-alive connection pooling, closed cleanly in a `finally` block.
   - **Thread-safe `RobotsPolicyCache`**: Caches parsed `RobotFileParser` rules per origin (`scheme://netloc`) using per-origin locks so `robots.txt` is fetched at most once per host without blocking other hosts.
   - **Per-host `HostRateLimiter`** (inspired by host-frontier scheduling in Mercator/Nutch/StormCrawler): Reserves future per-host dispatch timestamps under a brief lock and sleeps outside the lock so different hosts run concurrently while enforcing `max(min_delay, crawl_delay)` per host.
   - **Optional bounded retries** (`--retries`): Supports limited retries with short linear backoff for transient timeouts, connection errors, and `429`/`5xx` status codes identically across sequential and parallel modes.

4. **Why Multithreading Scales Under the GIL (and When It Doesn't)**:
   Python's GIL serializes CPU bytecode execution, while socket I/O and `time.sleep()` release the GIL. I/O-bound page fetching overlaps cleanly across threads, whereas CPU-heavy HTML parsing on huge pages (e.g., `https://html.spec.whatwg.org/` with `69,468` `<a>` tags) stays GIL-bound and limits multi-worker speedup.

---

## Live vs Local Benchmark

`benchmark.py` supports two modes (`--mode local` and `--mode live`), writing to separate output files so live runs never overwrite local results:

- **Local mode (default):** Controlled, repeatable cluster of `10` local `ThreadingHTTPServer` origins (`0.03s` simulated latency, `0.01s` polite delay, `robots.txt` enabled). Writes `benchmark_results.csv`, `benchmark_system_info.json`, and `benchmark_plot.png`.
  ```bash
  python benchmark.py
  ```
- **Live mode:** Real public HTTPS URLs from `--urls-file` (default `sample_urls.txt`, `0.1s` polite delay, `robots.txt` enabled, `workers <= 8`). Performs an untimed DNS/TLS warm-up and shuffles configuration order per repetition to avoid network-drift bias. Writes `benchmark_live_results.csv`, `benchmark_live_system_info.json`, and `benchmark_live_plot.png`.
  ```bash
  python benchmark.py --mode live --urls-file sample_urls.txt
  ```
- **Quick live demo (faster for class/viva demos):**
  ```bash
  python benchmark.py --mode live --sizes 10 30 --reps 2
  ```

**Environment:** Python `3.14.7`, `Windows-11-10.0.26300-SP0`, `12th Gen Intel(R) Core(TM) i5-1245U` (`12` logical cores), `15.64 GiB` RAM. Speedup `S(p) = T_seq / T(p)`, efficiency `E(p) = S(p) / p` (Assignment 1 Section 7).

### Investigation of Earlier >100% Local Efficiency

An initial version of `benchmark.py` produced local speedups up to `9.23x` on `8` workers (`115%–117%` efficiency). Profiling isolated the true root causes:
1. **`Connection: close` socket churn in `BenchmarkHandler`:** The local test server originally sent `Connection: close`, disabling HTTP/1.1 persistent connections in `requests.Session`. Every single URL (plus `/robots.txt`) had to open a fresh loopback TCP connection and spawn a new `ThreadingHTTPServer` thread (`~46ms/req` sequentially vs. `~32–36ms/req` with HTTP/1.1 `keep-alive`).
2. **Cold start & fixed execution order:** Sequential runs executed cold first without an untimed warm-up or repetition shuffling.
3. **Timer resolution ruled out:** Direct measurement of `time.sleep(0.025)` on this Windows host gave `mean = 25.75ms, std = 0.62ms` across 50 samples, proving Windows timer quantization was *not* the cause.

After switching `BenchmarkHandler` to HTTP/1.1 persistent connections (`keep-alive`), adding an untimed warm-up, and shuffling configuration order per repetition, all multi-worker local efficiencies dropped below `100%` (`62.87%–98.84%`).

### Local Benchmark Results (`python benchmark.py`, 5 reps)

| URLs | Mode | Workers (`p`) | Avg Time (s) | Std Dev (s) | Speedup `S(p)` | Efficiency `E(p)` |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 10 | sequential | 1 | 0.4922 | 0.0204 | 1.00x | 100.00% |
| 10 | parallel | 1 | 0.4932 | 0.0264 | 1.00x | 99.80% |
| 10 | parallel | 2 | 0.2507 | 0.0222 | 1.96x | 98.15% |
| 10 | parallel | 4 | 0.1369 | 0.0162 | 3.60x | 89.89% |
| 10 | parallel | 8 | 0.0978 | 0.0091 | 5.03x | 62.87% |
| 30 | sequential | 1 | 1.1487 | 0.0101 | 1.00x | 100.00% |
| 30 | parallel | 1 | 1.1552 | 0.0189 | 0.99x | 99.44% |
| 30 | parallel | 2 | 0.6102 | 0.0245 | 1.88x | 94.13% |
| 30 | parallel | 4 | 0.3288 | 0.0140 | 3.49x | 87.35% |
| 30 | parallel | 8 | 0.1798 | 0.0071 | 6.39x | 79.87% |
| 60 | sequential | 1 | 2.1561 | 0.0278 | 1.00x | 100.00% |
| 60 | parallel | 1 | 2.1478 | 0.0140 | 1.00x | 100.38% |
| 60 | parallel | 2 | 1.1060 | 0.0242 | 1.95x | 97.47% |
| 60 | parallel | 4 | 0.6063 | 0.0220 | 3.56x | 88.90% |
| 60 | parallel | 8 | 0.3435 | 0.0123 | 6.28x | 78.45% |
| 100 | sequential | 1 | 3.4875 | 0.0256 | 1.00x | 100.00% |
| 100 | parallel | 1 | 3.5007 | 0.0294 | 1.00x | 99.62% |
| 100 | parallel | 2 | 1.7641 | 0.0621 | 1.98x | 98.84% |
| 100 | parallel | 4 | 0.9746 | 0.0300 | 3.58x | 89.46% |
| 100 | parallel | 8 | 0.5293 | 0.0095 | 6.59x | 82.36% |

![Local Benchmark Plot](benchmark_plot.png)

### Live Internet Benchmark Results (`--mode live --sizes 10 30 --reps 2 --timeout 6`)

| URLs | Mode | Workers (`p`) | Avg Time (s) | Std Dev (s) | Speedup `S(p)` | Efficiency `E(p)` | Avg OK / Err |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 10 | sequential | 1 | 15.1480 | 0.1360 | 1.00x | 100.00% | 10.0 / 0.0 |
| 10 | parallel | 1 | 14.6446 | 1.0026 | 1.03x | 103.44% | 10.0 / 0.0 |
| 10 | parallel | 2 | 13.0531 | 1.7897 | 1.16x | 58.02% | 10.0 / 0.0 |
| 10 | parallel | 4 | 7.7360 | 2.5234 | 1.96x | 48.95% | 10.0 / 0.0 |
| 10 | parallel | 8 | 6.8759 | 4.3345 | 2.20x | 27.54% | 10.0 / 0.0 |
| 30 | sequential | 1 | 86.4182 | 20.5136 | 1.00x | 100.00% | 29.5 / 0.5 |
| 30 | parallel | 1 | 80.6699 | 13.0794 | 1.07x | 107.13% | 28.5 / 1.5 |
| 30 | parallel | 2 | 41.4340 | 4.9358 | 2.09x | 104.28% | 30.0 / 0.0 |
| 30 | parallel | 4 | 33.5991 | 5.0434 | 2.57x | 64.30% | 30.0 / 0.0 |
| 30 | parallel | 8 | 32.2852 | 16.3435 | 2.68x | 33.46% | 30.0 / 0.0 |

![Live Internet Benchmark Plot](benchmark_live_plot.png)

### Local vs. Live Comparison Summary

| Metric (30 URLs) | Local (`0.03s` sim latency) | Live Internet (`--timeout 6`) | Why They Differ |
| :--- | :--- | :--- | :--- |
| Sequential Avg Time | `1.1487s` (`±0.0101s`) | `86.4182s` (`±20.5136s`) | Real TLS handshakes, WAN latency, and server variance dominate live runs |
| 4-Worker Speedup | `3.49x` (`87.35%` eff.) | `2.57x` (`64.30%` eff.) | Slow outlier hosts and large HTML pages constrain live scaling |
| 8-Worker Speedup | `6.39x` (`79.87%` eff.) | `2.68x` (`33.46%` eff.) | `html.spec.whatwg.org` (`69,468` links) creates a GIL/straggler floor near `~32s` |
| Transient Failures | `0.0 / 30` | `0.0–1.5 / 30` | Live hosts occasionally exceed `6s` timeout; crawler records errors without crashing |

---

## Acknowledgements / References

1. **10elements/crawler** (`https://github.com/10elements/crawler`)
   - **License:** No `LICENSE` file or explicit license terms are included in the repository (`README.md` leaves the `## License` section empty); default copyright applies, and no code was copied or imported.
   - **What was learned:** Replacing manual `threading.Thread` + `queue.Queue` worker boilerplate (`crawler.py`) with `concurrent.futures.ThreadPoolExecutor` (`crawler_concurrent.py`), and understanding I/O concurrency under the GIL vs. `ProcessPoolExecutor`.

2. **erikvanzijst Python crawler gist** (`https://gist.github.com/71fc21fb10b8a112b741b7c152cb6248`)
   - **License:** No `LICENSE` file or explicit license header is present in the gist; default copyright applies, and no code was copied or imported.
   - **What was learned:** Structuring comparable single-threaded (`st.py`), multithreaded (`mt.py`), and multiprocessing (`mp.py`, `mp2.py`) crawlers; reusing `requests.Session` for connection pooling; and avoiding shared mutable `Session`/counter state across worker threads by using thread-local sessions and returning immutable records to the main thread.

3. **Academic & Technical References (from Assignments 1 & 2)**
   - J. Cho and H. Garcia-Molina, *"Parallel Crawlers,"* Proceedings of the 11th International World Wide Web Conference (WWW), 2002, pp. 124–135.
   - A. Heydon and M. Najork, *"Mercator: A Scalable, Extensible Web Crawler,"* World Wide Web, vol. 2, pp. 219–229, 1999.
   - **Python Standard Library Documentation** (`https://docs.python.org/3/library/`): `concurrent.futures`, `time`, `csv`, `threading`, `urllib.robotparser`, `urllib.parse`, `http.server`.
   - **Requests Documentation** (`https://requests.readthedocs.io/`): `requests.Session`, timeouts, and exception handling.
   - **Beautiful Soup 4 Documentation** (`https://www.crummy.com/software/BeautifulSoup/bs4/doc/`): HTML parsing and tag queries.
