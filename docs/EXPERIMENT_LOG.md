# Experiment log

Every experiment command that produced a file under `results/` (or a calibration number
quoted in docs) is listed here with its date and outputs. Machine: 12th Gen Intel Core
i5-1245U (10 physical / 12 logical), 15.6 GB RAM, Windows 11 10.0.26300, CPython 3.14.7
(GIL build) unless stated otherwise. Full environment snapshots live in each output
folder's `system_info.json` and `env/`.

## 2026-12-17 — parse-cost probe (calibration input, not a result file)

`extract_full_page_data` on generated pages (lxml backend), min of repeated runs:
~5 KB → 1.7 ms, ~200 KB → 52 ms, ~2.5 MB → 682 ms.

## 2026-12-17 — preset calibration (single untimed-protocol runs, scratch output)

Command (scratch script; one serial and one threads p=12 run after a p=4 warm-up):
synthetic site out-of-process, `crawl_kwargs_for(spec)`.

| preset pages | serial s | threads p=12 s |
|---|---|---|
| 45  | 5.02  | 2.72  |
| 220 | 23.41 | 15.44 |
| 760 | 83.23 | 60.16 |

Decision: small → 40 pages, large → 640 pages (targets ≈4 s and ≈70 s serial); medium kept
at 220. The official numbers are the matrix runs below, not these.

## 2026-12-16 — A3 crawl matrix (partial)
- Command: `scripts/run_experiments.ps1` (started 21:17:33Z), stopped by user request after ~35 min.
- Completed: small 65/65 runs, medium 60/65 runs, large 0 runs.
- `py -3.14 -m experiments.run_matrix --summarize-only` and `py -3.14 -m experiments.plots` regenerated summary.csv and plots from the 125 raw rows.
- To finish: `py -3.14 -m experiments.run_matrix --resume` (runs only the missing rows).

## 2026-12-17 — Phase 3 analytics serial calibration (py -3.14, GIL build)
One serial run each (scratch script calling the library functions, seed 440):

| size | docs / nodes | MinHash+LSH | TF-IDF index | PageRank (27 iters) |
|---|---|---|---|---|
| small | 5,000 docs / 200k nodes (1.60M edges) | 1.52 s | 1.07 s | 0.51 s |
| large | 50,000 docs / 2M nodes (16.0M edges) | 11.02 s | 9.06 s | 10.21 s |

Full matrix not run yet: `py -3.14 -m analytics.bench` (writes results/analytics/).

## 2026-12-17 — Phase 4 intra-page crossover
- Command: `py -3.14 -m experiments.intrapage_crossover` (sizes 2 KB–4 MB, k ∈ {2,4,8}, 5 reps, warm spawn process pool of 8).
- Output: results/intrapage/raw.csv, summary.csv, intrapage_crossover.png. 220 runs, 0 equality failures.
- Measured: split slower than whole at 2 and 4 KB (speedup 0.81–0.91); faster from 8 KB (1.14–1.23); k=4 ≈ 1.7–1.8× and k=8 up to 2.07× for 64 KB–2 MB.
- Note: the 4 MB whole-page mean was 6.93 s in a first run and 4.65 s in this run (same code); variance between runs on this laptop is large.

## 2026-12-20 — A3 crawl matrix (complete, replaces the partial 2026-12-16 run)
- Commands (run on AC power):
  1. `py -3.14 -m experiments.run_matrix --overwrite --sizes small medium --variants seq threads threads-streaming hybrid-process --workers 1 2 4 8 10 12 --reps 5`
  2. `py -3.14 -m experiments.run_matrix --resume --sizes large --variants seq threads hybrid-process --workers 1 2 4 8 10 12 --reps 5`
- First run started 09:01:55Z, last run started 10:05:36Z. `results/run_meta.json` and `system_info.json` describe command 2 only (each invocation rewrites them).
- Completed: small 95/95, medium 95/95, large 65/65 = 255 runs; every run verified (195 PASS-exact, 60 PASS-set; PASS-set is the streaming variant). `threads-streaming` was not run on large, to save time.
- Code: commit 89d9c76. Rows say `+dirty` because the work tree had an untracked docs file and the results files being rewritten; crawler code was unmodified.
- `--summarize-only` reproduced summary.csv exactly; `py -3.14 -m experiments.plots` wrote 15 plots to results/plots/.
- `py -3.14 verify.py`: 13/13 cases passed. `py -3.14 -m pytest -q`: 170 passed, 1 skipped.
- The 2026-12-16 rows remain in git history (commit 779cebc) and are not mixed into this data.

## 2026-12-20 — Lab techniques: OpenMP, MPI (hpc/)
- Commands: `py -3.14 -m experiments.lab_bench --only omp --reps 5`, then `--only mpi --reps 3`, then `--only crawl --reps 3`.
- Output: results/labs/openmp.csv (165 rows), mpi.csv (32 rows), mpi_crawl.csv (18 rows), system_info.json (rewritten by each command). Every variant equalled serial except the deliberate race.
- Run on BATTERY power (power_plugged = false), so do not compare with the 2026-12-20 crawl matrix, which ran on AC power. OpenMP ran in WSL, MPI in Windows processes.
- Two earlier attempts were discarded: one was interrupted by laptop sleep (no files written); in one MPI run the waiting ranks spun at full CPU and slowed the serial reference (2.10 s at P=1, 3.15 s at P=8). Waiting ranks now sleep (`idle_barrier`) and mpi.csv was measured again.
- Lab 11 (CUDA/GPU) skipped: no NVIDIA GPU on this laptop.

## 2026-12-21 — Final project step 1: cold vs warm parse-pool start (small)
- Command: `py -3.14 -m experiments.run_matrix --sizes small --variants seq hybrid-process hybrid-process-warm --workers 1 2 4 8 10 12 --reps 5 --out results/pool_start`
- Code: commit b2dc961. On mains power (power_plugged = true, Balanced plan). `git_dirty` = true only because of untracked files (Lab/, the plan, the A3 .docx); no tracked file was changed.
- Output: results/pool_start/raw_runs.csv (65 rows, all PASS-exact), summary.csv, system_info.json, run_meta.json, plots/.
- `hybrid-process` = pool started inside the timed region (cold); `hybrid-process-warm` = pool started and warmed just before the timer (start-up in `pool_prestart_s`, not in `wall_s`).
- Medium and large not run yet: `--sizes medium large --resume` into the same folder.

## 2026-12-21 — Step 2: fixed vs static vs adaptive routing (small)
- `py -3.14 -m experiments.run_matrix --sizes small --variants seq hybrid-process hybrid-static hybrid-adaptive --workers 1 2 4 8 10 12 --reps 5 --out results/router` (commit 619afc6, mains power).
- 95 rows, all PASS-exact. Serial mean 5.02 s (4.38 s in the step-1 run earlier the same day: the machine was slower in this run, so compare variants only within this folder).
- All variants start the pool inside the timed region (cold).

## 2026-12-21 Step 3: backpressure (queue size x fetch/parse mix)

`py -3.14 -m experiments.backpressure --size medium --queues 1 4 32 100000 --mixes 8x2 8x8 --reps 3` -> `results/backpressure/` (24 runs, all verified exact).
8x2 (parse-bound): queue 1 -> 9.20 s, 38.3 s fetch-blocked, 503 MB; unbounded -> 8.35 s, 79 items queued, 532 MB.
8x8 (balanced): 6.54-7.06 s at every queue size; the queue never goes past 17 items.

## 2026-12-21 Step 4: parser backends and the GIL

`py -3.14 -m experiments.parser_agreement --size small` -> `results/parsers/agreement.json`: lxml and html.parser give the same title, headings, text, links, images, page type and content hash on all 39 pages (the synthetic HTML is well-formed, so this does not test broken markup).
`py -3.14 -m experiments.gil_comparison --parsers lxml html.parser --workers 1 2 4 8 --reps 3 --pages 100` -> `results/gil/` (all verified). GIL build only; Python 3.14t (free-threaded) is not installed, so the no-GIL column is not measured.

## 2026-12-21 Step 5: intra-page split by page structure

`py -3.14 -m experiments.intrapage_structure --sizes-kb 128 512 2048 --chunks 4 --reps 3` -> `results/intrapage_structure/` (every split result equal to the whole-page parse).

## 2026-12-21 Step 6: dynamic content

`py -3.14 -m experiments.dynamic_site --reps 3` -> `results/dynamic/`. Render column not measured: Playwright is not installed (`pip install -r requirements-render.txt` then `playwright install chromium`, about 150 MB, then rerun the same command).

## 2026-12-21 Step 7: analytics scaling and PageRank on the crawled graph

`py -3.14 -m analytics.bench --sizes small medium --workers 1 2 4 8 --reps 3 --out results/analytics_final` (14 min, all verified) and `py -3.14 -m experiments.pagerank_crawl --size medium --workers 2 4 8 --reps 3` (235 pages, 1,580 links; all verified).

## 2026-12-21 Step 8: dashboard streaming overhead

`py -3.14 -m experiments.dashboard_overhead --size small --reps 3`: streaming off 2.198 s, on 2.210 s (+0.5%).
