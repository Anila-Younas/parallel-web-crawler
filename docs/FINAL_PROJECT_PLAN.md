# Final project plan: workload-aware hybrid parallel web crawler

## Where we are
Assignment 3 is submitted (or about to be). The project already has: sequential and threaded crawlers with level-BFS and a Mercator-style streaming frontier, per-host politeness and AutoThrottle, a hybrid fetch→parse pipeline with a bounded queue and a warm process pool (`crawler/pipeline.py`), parser backend selection (html.parser / lxml, free-threaded aware), structure-aware intra-page splitting (`crawler/intrapage.py`), Playwright render fallback, change detection, corpus analytics (MinHash/LSH, shared-memory PageRank, MapReduce TF-IDF), the synthetic site, `run_matrix.py`, `verify.py`, and the event emitter. Read these before building anything, and extend them rather than rewriting them.

## The idea that ties it together
Web pages are not equal work. A 5 KB static page, a 3 MB page, and a JavaScript app each have a different bottleneck (network, GIL-bound parsing, browser rendering). The final project shows that a crawler which **decides per page how to process it** beats one that treats every page the same, and that each of those decisions is backed by a measurement.

Working title: *An Adaptive Hybrid Parallel Web Crawler for Heterogeneous Web Workloads.*

Research questions the experiments must answer:
- RQ1: How does hybrid execution (threads for I/O, processes for parsing) change crawl performance compared with threads alone?
- RQ2: Can workload-aware scheduling reduce idle time and total time when page costs are very uneven?
- RQ3: When does splitting a single page across workers pay off, and does it depend on page structure as well as size?
- RQ4: What do dynamic content (rendering) and corpus-level dependencies (PageRank iterations) cost in a parallel system?

Hypotheses should be stated in a testable form, and the write-up should say plainly when one is not supported.

## Steps, in order
Do one step at a time. When it is done, commit it, keep `pytest` green, add an entry to `docs/EXPERIMENT_LOG.md`, and tell me briefly what changed. For any benchmark that runs longer than about 10 minutes, give me the command to run myself instead of running it.

### 1. Pool startup cost
Hybrid currently pays 1–2 s of process-pool startup inside the timed region, which hurts small inputs. Keep that honest end-to-end number. Also record the startup cost separately, and add a variant where the pool is created before timing starts, so we can show both "cold" and "warm" behaviour.

### 2. Adaptive scheduler (the main contribution)
Add a router between fetch and parse that classifies each fetched page and picks a route:
- small or simple pages: parse inline in the fetch thread;
- large pages with enough safe split points: split and parse the pieces across the process pool;
- other CPU-heavy pages: whole-page parse in the process pool;
- pages that look JavaScript-dependent: the render pool.

Features to classify on: byte size, a cheap estimate of tag density or split-point count, content type, and the existing dynamic-page heuristic. Thresholds go in config or CLI flags, starting from what steps 4–5 measure. Emit the chosen route in events and in results.csv.

Experiment: on the same mixed synthetic workload, compare (a) one fixed strategy for every page, (b) static allocation, and (c) adaptive. Record total time, speedup, worker utilization, imbalance, and peak memory, and verify that the outputs are identical. If adaptive does not win, report that honestly.

### 3. Backpressure
Sweep the parse queue size from 1 to a very large, effectively unbounded value, across a few worker mixes, and record throughput, peak memory, and time fetchers spent blocked. The point is to show why the queue is bounded and how big it should be.

### 4. Parser experiment
Compare html.parser and lxml, each sequentially, with threads, and with processes, plus the free-threaded 3.14t build if it is installed. The question: are processes really required, or does a native parser that releases the GIL make threads enough? Use the same pages, and check that both parsers' extracted outputs agree. Where they legitimately differ, explain how.

### 5. Intra-page splitting, extended
The current crossover experiment uses one generated page shape. Add a structural-density axis: many small sections, a few large ones, deep nesting, and table-heavy pages where few safe cuts exist. Report end-to-end time (split + transfer + parse + merge) and the equality check. Show whether the profitable threshold depends on structure, and feed the result into the scheduler.

### 6. Dynamic content
Build a small local test site with five page types: static, React-style (empty root and client-side rendering), AJAX-loaded, delayed content, and infinite scroll. For each type, compare plain requests, embedded-JSON extraction, and Playwright rendering on content completeness (expected text and links found) and cost (time, CPU, memory). Make rendering selective via the scheduler. Tests that need Playwright are skipped when it is not installed.

### 7. Analytics as their own parallel workloads
For PageRank, report time per iteration, iterations to convergence, and compute time vs. synchronization time, on synthetic graphs of several sizes and on the real crawled graph. For TF-IDF, show the global document-frequency aggregation step. For duplicate detection, show that no pair is missed or double-counted compared with the serial result. Each needs serial vs. parallel tables with the same metrics as Assignment 3 (S, E, Karp–Flatt).

### 8. Dashboard (last)
FastAPI plus plain HTML/JS, using Chart.js and a graph library from a CDN, with no build step. Pages:
- Launch a crawl.
- Live view: per-worker timeline coloured by stage, the route the scheduler chose per page, queue depth, and per-host delays.
- Results: real CSVs from the experiments above.
- Corpus explorer: search, duplicate clusters, link graph sized by PageRank.

Bridge events to the server thread-safely and stream them with SSE. Official benchmarks must run without the dashboard. Measure the dashboard's overhead with streaming on vs. off.

### 9. MPI (only if I confirm it is required)
Ask me before starting. If confirmed: use mpi4py, give each rank a hash partition of hosts, exchange discovered URLs between ranks after each level, gather results on rank 0, and time communication separately from computation.

### 10. Packaging
- README: how to install and run everything, and one script that reproduces every result.
- DESIGN_NOTES.md as short technical notes:
  - the CCP mapping: conflicting requirements, depth of analysis, interdependence, uncommon issues;
  - which course concept each part demonstrates;
  - which idea came from each Assignment 2 system;
  - design changes since Assignment 1 and why;
  - why the code is free of races and deadlocks (who owns what state, bounded queues, timeouts, release in `finally`);
  - known limitations.

## Ground rules
- Every number comes from a real run. Never invent, smooth, or adjust results.
- Don't write report prose. I write the report. I need code, data, plots, and short notes.
- Keep existing CLI flags and outputs working.
- Workers never touch shared state or write files.
- Tests stay offline.
- If something in this plan doesn't make sense once you've read the code, tell me rather than forcing it.
