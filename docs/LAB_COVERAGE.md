# Lab concepts in this project (Labs 1-11)

Where each concept from the lab manuals and tasks is used, and what it does for the crawler.

- **Before** = already in the crawler or analytics code. **New** = added in `hpc/` for this mapping.
- C = `hpc/native/corpus_omp.c`, run with `py -3.14 -m hpc.native --cmd <name>`.
- Exercises are not copied. Each technique works on crawl data: pages, links, scores, hosts.
- Every parallel result is compared with a serial one (`tests/test_hpc.py`).

## Lab 1: tools, sequential / parallel / distributed

| Concept | Where | Use | Status |
|---|---|---|---|
| Tool checklist (GCC, OpenMP, MPI, CUDA, OpenCL) | `hpc/envcheck.py` | shows what this machine can run | New |
| Sequential, parallel, distributed | `crawler/sequential.py`, `crawler/parallel.py`, `hpc/mpi_crawl.py` | the same crawl in three models | Before + New |
| Sum with reduction, speedup | C `stats` | words in the corpus | New |
| OpenCL | `hpc/envcheck.py` | detection only, as in the lab task | Blocked on this laptop, see Limits |

## Lab 2: OpenMP basics

| Concept | Where | Use | Status |
|---|---|---|---|
| Parallel region, thread id, team size | C `team` | which thread owns which pages | New |
| Manual block partition, uneven N | C `team`, `stats` | each page handled exactly once | New |
| Shared and private variables | C `team` | shared page flags, private id | New |
| Count / first / last occurrence, `critical` merge | C `stats` (critical-merge) | find a word in all pages | New |
| Thread count chosen at run time | `--threads`, `--workers` | every tool | Before + New |

## Lab 3: loops and performance

| Concept | Where | Use | Status |
|---|---|---|---|
| `parallel for`, `reduction(+, min, max)` | C `stats` (reduction) | words, sum of squares, shortest and longest page | New |
| static / dynamic / guided, chunk 1, 4, 8, 16 | C `schedule` | pages of uneven length, with imbalance | New |
| The same idea in Python | `crawler/parallel.py --schedule`, `analytics/shared.py` | crawl and analytics load balance | Before |
| Speedup, efficiency, Amdahl, Karp-Flatt | `experiments/run_matrix.py`, `plots.py` | Assignment 3 results | Before |

## Lab 4: sections, tasks, nesting

| Concept | Where | Use | Status |
|---|---|---|---|
| `sections`, `nowait`, uneven sections | C `stats` (sections) | four different corpus reports at once | New |
| `task`, `single`, `taskwait`, recursive merge sort, cutoff | C `index` | sort all word postings into an inverted index | New |
| Task dependencies (`depend`) | C `pipeline` | tokenize, then sort, then fold per batch | New |
| Nested parallelism, oversubscription | C `diff` (2x2, 2x4, 4x2, 4x4) | page pairs outside, table cells inside | New |
| Splitting one big job, with a threshold | `crawler/intrapage.py --split-min-bytes` | parse one large page in parts | Before |

## Lab 5: synchronization

| Concept | Where | Use | Status |
|---|---|---|---|
| Data race (labelled intentionally incorrect) | C `sync` (race-INCORRECT) | shows the lost updates | New |
| `critical`, `atomic`, `omp_lock_t`, cost comparison | C `sync` | one shared word counter | New |
| `barrier` between phases | C `index` | count, prefix sum, fill | New |
| Barriers in Python | `analytics/pagerank.py` | two per iteration | Before |
| Locks, semaphores, bounded queue | `crawler/common.py`, `crawler/pipeline.py` | per-host delay, back-pressure | Before |

## Lab 6: MPI processes and messages

| Concept | Where | Use | Status |
|---|---|---|---|
| Init, rank, size, communicator, processor name | `hpc/envcheck.py`, all `hpc/mpi_*.py` | mpi4py calls Init and Finalize itself | New |
| Send / Recv, tags, status | `hpc/mpi_crawl.py --mode master`, `hpc/mpi_plan.py` | hand out URLs, share settings | New |
| Master-worker, `MPI_ANY_SOURCE` | `hpc/mpi_crawl.py --mode master` | a free worker gets the next page | New |
| Token ring | `hpc/mpi_crawl.py` (`ring_count`) | second count of crawled pages | New |
| Block decomposition with remainder | `hpc/mpi_common.py` (`block_counts`) | any number of processes | New |
| Deadlock, even/odd fix | `hpc/mpi_deadlock.py` | unsafe version labelled incorrect | New |

## Lab 7: collectives

| Concept | Where | Use | Status |
|---|---|---|---|
| Bcast | `hpc/mpi_pagerank.py`, `mpi_crawl.py` | settings, seeds, degrees | New |
| Scatter / Scatterv | `hpc/mpi_pagerank.py`, `mpi_plan.py` | graph rows, page scores | New |
| Gather / Gatherv | `hpc/mpi_pagerank.py`, `mpi_crawl.py` | final ranks, crawl records | New |
| Reduce (SUM, MAX, LAND) | `hpc/mpi_common.py`, `mpi_pagerank.py`, `mpi_plan.py` | parallel time = slowest rank | New |
| Allreduce | `hpc/mpi_pagerank.py`, `mpi_crawl.py` | converged? any pages left? | New |
| Beyond the lab: Alltoall, Allgatherv | `hpc/mpi_crawl.py`, `mpi_pagerank.py` | links to their owner; full rank vector | New |

## Lab 8: vectors, matrices, scalability

| Concept | Where | Use | Status |
|---|---|---|---|
| Matrix-vector product by rows | `hpc/mpi_pagerank.py` | one PageRank step, sparse matrix | New |
| Point-to-point vs collective | `hpc/mpi_plan.py` (config), `mpi_crawl.py --exchange` | same result both ways | New |
| `MPI_Barrier`, `MPI_Wtime`, Reduce(MAX) | all `hpc/mpi_*.py` benchmarks | fair start, slowest rank | New |
| `MPI_Sendrecv` | `hpc/mpi_crawl.py --exchange sendrecv` | safe link exchange | New |
| Communication overhead, strong and weak scaling | `hpc/mpi_pagerank.py [--weak]` | `comm_share` column | New |

## Lab 9: divide-and-conquer, greedy

| Concept | Where | Use | Status |
|---|---|---|---|
| Block merge sort, root merge bottleneck | `hpc/mpi_plan.py` (merge-sort) | pages ordered by score | New |
| Activity selection, earliest finish first | `hpc/mpi_plan.py` (recrawl-schedule) | most re-crawls in quiet windows | New |
| Best candidate, fixed tie-breaking | `hpc/mpi_plan.py` (best-page, best-page-tie) | highest-scoring page | New |

## Lab 10: dynamic programming, backtracking

| Concept | Where | Use | Status |
|---|---|---|---|
| Edit distance by anti-diagonals | C `diff` | how different two near-duplicate pages are | New |
| Backtracking with pruning | C `budget` | best pages to re-crawl under a byte budget and a per-host limit (in place of N-Queens) | New |
| Private state per branch, static vs dynamic | C `budget` | uneven search branches | New |

## Lab 11: CUDA

| Concept | Where | Use | Status |
|---|---|---|---|
| Host/device steps, copies, synchronize | `hpc/gpu.py` | score every page | New, simulator only |
| Kernel, device function, SPMD | `squash`, `sigmoid` | text score to 0..1 | New, simulator only |
| Blocks, threads, global index, bounds check | `thread_map`, `blocks_for` | one thread per page | New, simulator only |
| Vector addition, SAXPY, grid-stride loop | `add`, `saxpy` | add the PageRank part | New, simulator only |
| CUDA events: copy vs kernel time | `hpc/gpu.py` | printed only on a real GPU | Not measured |

## Limits

- **CUDA:** this laptop has no NVIDIA GPU. The kernels were checked for correctness in Numba's
  simulator. There are no GPU timings; for those, run `hpc/gpu.py` on Google Colab (T4).
- **OpenCL:** a Windows Application Control policy blocks the pyopencl library. Not bypassed.
- **MPI:** all ranks ran on one laptop, so no real network was involved.
- **OpenMP:** compiled with gcc inside WSL. Compare its times only with each other.
- **MPI crawl:** has no `--max-pages` and no rendering. It finds the same pages with the same content
  as the serial crawl, but a page's recorded parent can differ.
