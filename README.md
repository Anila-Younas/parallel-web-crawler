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
│   ├── __init__.py       # Package exports (lazy runner exports for clean -m execution)
│   ├── common.py         # URL validation/loading, robots.txt cache, rate limiter, fetch, HTML extraction, CSV writer
│   ├── sequential.py     # Sequential baseline crawler and CLI
│   └── parallel.py       # ThreadPoolExecutor parallel crawler and CLI
├── tests/
│   ├── __init__.py
│   ├── conftest.py       # Local multithreaded HTTP test server fixture
│   └── test_crawler.py   # Equivalence, ordering, error, robots.txt, and retry tests
├── benchmark.py          # Multi-size, multi-worker timing suite + CSV/JSON/plot generator
├── benchmark_results.csv
├── benchmark_system_info.json
├── benchmark_plot.png
├── sample_urls.txt       # Sample input URL list
├── requirements.txt
└── .gitignore            # Excludes references/, caches, and results.csv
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

### 3. Input & Output Specification

- **Input**: UTF-8 text file with one HTTP/HTTPS URL per line. Empty lines are stripped/ignored, duplicate URLs are removed while preserving first-seen order (`O(N)` set lookup), and each unique entry receives a stable 1-based `id`.
- **Output (`results.csv`)**: One row per unique URL, strictly in input order, with columns:
  `id, url, title, status, link_count, fetch_duration, error`
- **No recursive crawling**: Only the target page is fetched and its `<a href="...">` links are counted.
- **Error resilience**: Invalid URLs, `robots.txt` disallowances, timeouts, connection errors, HTTP 4xx/5xx responses, and non-HTML MIME types produce a row with a descriptive `error` message without stopping the crawl.

### 4. Tests

Run the automated test suite (which spins up a local `ThreadingHTTPServer` serving fast, slow, flaky 503, 404, non-HTML, and `robots.txt`-restricted routes):

```bash
python -m pytest -v
```

### 5. Benchmarks

Run the timing benchmark across `10, 30, 60, 100` URLs for sequential mode and `1, 2, 4, 8` worker threads (`5` repetitions each):

```bash
python benchmark.py
```

This generates `benchmark_results.csv`, `benchmark_system_info.json`, and `benchmark_plot.png`.

---

## Design Explanation (Aligned with Assignments 1 & 2)

1. **Task Parallelism & Shared-Memory Scope (`crawler/parallel.py`)**:
   As established in Assignments 1 and 2, for fixed-list workloads of `10–100` URLs, single-machine shared-memory multithreading avoids the coordination and broker overhead of distributed frameworks (e.g., Kafka/Redis clusters). Each URL is submitted as an independent task to `ThreadPoolExecutor`.

2. **Worker Isolation & Single-Writer CSV Output**:
   Worker threads never write to `results.csv` and never mutate shared output lists. Each worker returns one immutable `CrawlResult` dataclass via its `Future`. The main thread collects completed futures via `as_completed()`, places each record into `ordered_results[record.id - 1]` by its stable input `id`, and writes `results.csv` once at the end.

3. **Thread-Safe HTTP Sessions, `robots.txt`, and Host-Based Politeness (`crawler/common.py`)**:
   - **Thread-local `requests.Session`**: Rather than sharing one mutable `requests.Session` across threads, each worker thread lazily creates and reuses a `threading.local()` session for HTTP keep-alive connection pooling, closed cleanly in a `finally` block.
   - **Thread-safe `RobotsPolicyCache`**: Caches parsed `RobotFileParser` rules per origin (`scheme://netloc`) using per-origin locks so `robots.txt` is fetched at most once per host without blocking other hosts.
   - **Per-host `HostRateLimiter`** (inspired by host-frontier scheduling in Mercator/Nutch/StormCrawler): Reserves future per-host dispatch timestamps under a brief lock and sleeps outside the lock so different hosts run concurrently while enforcing `max(min_delay, crawl_delay)` per host.
   - **Optional bounded retries** (`--retries`): Supports limited retries with short linear backoff for transient timeouts, connection errors, and `429`/`5xx` status codes identically across sequential and parallel modes.

4. **Why Multithreading Scales Under the GIL**:
   Python's Global Interpreter Lock serializes CPU bytecode execution, but socket I/O (`connect`, `send`, `recv`) and `time.sleep()` release the GIL. Since web page fetching is I/O-bound, `ThreadPoolExecutor` overlaps network waiting across workers.

---

## Measured Benchmark Results

Measured locally using `benchmark.py` (`time.perf_counter()` including CSV output in both modes, `5` repetitions per configuration, `10` local `ThreadingHTTPServer` origins with `0.025s` simulated server latency, `0.01s` per-host polite delay, `robots.txt` enabled):

- **Python**: `3.14.7`
- **OS**: `Windows-11-10.0.26300-SP0`
- **CPU**: `12th Gen Intel(R) Core(TM) i5-1245U` (`12` logical cores)
- **RAM**: `15.64 GiB`

Per Assignment 1 Section 7, speedup is computed against the true sequential baseline `S(p) = T_seq / T(p)`, and efficiency is `E(p) = S(p) / p` (`benchmark_results.csv` also records `speedup_vs_1_worker` to show thread-pool overhead).

| URLs | Mode | Workers (`p`) | Avg Time (s) | Std Dev (s) | Speedup `S(p) = T_seq / T(p)` | Efficiency `E(p) = S(p) / p` |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 10 | sequential | 1 | 0.5971 | 0.0232 | 1.00x | 100.00% |
| 10 | parallel | 1 | 0.5865 | 0.0475 | 1.02x | 101.81% |
| 10 | parallel | 2 | 0.2890 | 0.0210 | 2.07x | 103.30% |
| 10 | parallel | 4 | 0.1268 | 0.0129 | 4.71x | 117.76% |
| 10 | parallel | 8 | 0.1064 | 0.0099 | 5.61x | 70.12% |
| 30 | sequential | 1 | 1.4652 | 0.0479 | 1.00x | 100.00% |
| 30 | parallel | 1 | 1.4588 | 0.0774 | 1.00x | 100.44% |
| 30 | parallel | 2 | 0.6962 | 0.0576 | 2.10x | 105.23% |
| 30 | parallel | 4 | 0.3332 | 0.0274 | 4.40x | 109.94% |
| 30 | parallel | 8 | 0.1636 | 0.0056 | 8.95x | 111.92% |
| 60 | sequential | 1 | 2.8736 | 0.0779 | 1.00x | 100.00% |
| 60 | parallel | 1 | 2.7267 | 0.0632 | 1.05x | 105.39% |
| 60 | parallel | 2 | 1.4034 | 0.0495 | 2.05x | 102.38% |
| 60 | parallel | 4 | 0.6194 | 0.0368 | 4.64x | 115.98% |
| 60 | parallel | 8 | 0.3114 | 0.0119 | 9.23x | 115.33% |
| 100 | sequential | 1 | 4.5543 | 0.1028 | 1.00x | 100.00% |
| 100 | parallel | 1 | 4.6496 | 0.1281 | 0.98x | 97.95% |
| 100 | parallel | 2 | 2.2782 | 0.0435 | 2.00x | 99.95% |
| 100 | parallel | 4 | 1.0126 | 0.0317 | 4.50x | 112.44% |
| 100 | parallel | 8 | 0.4944 | 0.0162 | 9.21x | 115.15% |

![Execution Time and Speedup vs. Worker Count](benchmark_plot.png)

**Observations:**
- For `10` URLs at `8` workers, efficiency drops to `70.12%` (`5.61x` speedup) because `10` tasks cannot evenly occupy `8` threads (`8 + 2` wave imbalance) and thread-pool startup/teardown forms a larger fraction of total runtime.
- For `30`, `60`, and `100` URLs, parallel execution scales strongly up to `8.95x–9.23x` at `8` workers. Mild super-linear efficiency (`>100%`) reflects Windows sleep-timer quantization and HTTP/session warmup variance across short runs.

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
