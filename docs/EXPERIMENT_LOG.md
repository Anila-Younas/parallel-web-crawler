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
