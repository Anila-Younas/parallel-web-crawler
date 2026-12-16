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
