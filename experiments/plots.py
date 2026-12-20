"""Plot Assignment 3 metrics from results/summary.csv (never from hard-coded numbers).

For every (suite, variant) with p > 1 measurements, writes four PNGs into
``<out>/plots/``:

    <suite>_<variant>_time.png        mean wall time vs p (error bars = sample std)
    <suite>_<variant>_speedup.png     S(p) = T_seq / T(p), ideal S = p, fitted Amdahl curve
    <suite>_<variant>_efficiency.png  E(p) = S(p) / p
    <suite>_<variant>_karpflatt.png   Karp-Flatt e(p) (p >= 2)

plus ``<suite>_variants_speedup_<size>.png`` comparing variants on one size.
One line per input size; the serial time T_seq is drawn as a reference line
on the time plot.

Usage::

    py -3.14 -m experiments.plots --summary results/summary.csv --out results/plots
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

# Validated categorical slots 1..3 (blue, orange, aqua) on a white surface;
# slots 4+ only for the variant-comparison chart (legend + direct labels).
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#008a17", "#ec4647"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SIZE_ORDER = {"tiny": 0, "small": 1, "medium": 2, "large": 3}


def read_summary(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out: list[dict[str, Any]] = []
    for row in rows:
        conv: dict[str, Any] = dict(row)
        conv["workers"] = int(row["workers"])
        for key in (
            "mean_s",
            "std_s",
            "t_seq_mean_s",
            "speedup",
            "speedup_std",
            "efficiency",
            "karp_flatt",
            "amdahl_f",
            "amdahl_speedup",
        ):
            val = row.get(key, "")
            conv[key] = float(val) if val not in ("", None) else None
        out.append(conv)
    return out


def _style(ax: Any, *, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT_PRIMARY)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.grid(True, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY)


def _end_label(ax: Any, x: float, y: float, text: str) -> None:
    ax.annotate(
        text,
        (x, y),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=TEXT_PRIMARY,
    )


def _sizes(rows: Sequence[dict[str, Any]]) -> list[str]:
    return sorted({r["size"] for r in rows}, key=lambda s: (SIZE_ORDER.get(s, 99), s))


def _series(rows: Sequence[dict[str, Any]], size: str) -> list[dict[str, Any]]:
    return sorted((r for r in rows if r["size"] == size), key=lambda r: r["workers"])


def _line(ax: Any, xs: list[int], ys: list[float], color: str, label: str, yerr: list[float] | None = None) -> None:
    ax.errorbar(
        xs,
        ys,
        yerr=yerr,
        color=color,
        linewidth=2,
        marker="o",
        markersize=6,
        markeredgecolor="white",
        markeredgewidth=1.5,
        capsize=3,
        elinewidth=1,
        label=label,
        solid_capstyle="round",
    )


def _footer(fig: Any, note: str) -> None:
    fig.text(0.01, 0.01, note, fontsize=7, color=TEXT_SECONDARY, ha="left", va="bottom")


def plot_variant(
    rows: Sequence[dict[str, Any]],
    seq_rows: Sequence[dict[str, Any]],
    suite: str,
    variant: str,
    out_dir: Path,
    note: str,
) -> list[Path]:
    sizes = _sizes(rows)
    colors = {size: SERIES[i % 3] for i, size in enumerate(sizes)}
    all_p = sorted({r["workers"] for r in rows})
    pmax = max(all_p)
    written: list[Path] = []

    def new_fig() -> tuple[Any, Any]:
        fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=150)
        fig.subplots_adjust(left=0.1, right=0.86, top=0.9, bottom=0.27)
        return fig, ax

    # --- time --------------------------------------------------------------
    fig, ax = new_fig()
    for size in sizes:
        s = _series(rows, size)
        xs = [r["workers"] for r in s]
        ys = [r["mean_s"] for r in s]
        errs = [r["std_s"] or 0.0 for r in s]
        _line(ax, xs, ys, colors[size], f"{size}", errs)
        seq = next((r for r in seq_rows if r["size"] == size), None)
        if seq is not None:
            ax.axhline(seq["mean_s"], color=TEXT_SECONDARY, linewidth=1.2, linestyle=(0, (6, 4)))
            ax.annotate(
                f"T_seq {size} = {seq['mean_s']:.2f} s",
                (min(all_p), seq["mean_s"]),
                xytext=(2, 3),
                textcoords="offset points",
                va="bottom",
                fontsize=7,
                color=TEXT_SECONDARY,
            )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.tick_params(axis="y", which="both", labelsize=8, colors=TEXT_SECONDARY)
    ax.set_xticks(all_p)
    _style(ax, xlabel="workers p", ylabel="wall time (s, log scale)", title=f"{suite} / {variant}: execution time (mean ± std)")
    ax.legend(title="input size", frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=8)
    _footer(fig, note)
    written.append(_save(fig, out_dir / f"{suite}_{variant}_time.png"))

    # --- speedup -------------------------------------------------------------
    fig, ax = new_fig()
    ideal_x = [1, pmax]
    ax.plot(ideal_x, ideal_x, color=TEXT_SECONDARY, linewidth=1.5, linestyle=(0, (6, 4)), label="ideal S = p")
    _end_label(ax, pmax, pmax, "ideal S = p")
    for size in sizes:
        s = [r for r in _series(rows, size) if r["speedup"] is not None]
        if not s:
            continue
        xs = [r["workers"] for r in s]
        ys = [r["speedup"] for r in s]
        errs = [r["speedup_std"] or 0.0 for r in s]
        _line(ax, xs, ys, colors[size], f"{size} measured", errs)
        f = s[0]["amdahl_f"]
        if f is not None:
            grid = [1 + (pmax - 1) * i / 100 for i in range(101)]
            ax.plot(
                grid,
                [1.0 / (f + (1.0 - f) / p) for p in grid],
                color=colors[size],
                linewidth=1.5,
                linestyle=(0, (1, 2)),
                label=f"{size} Amdahl fit f={f:.3f}",
            )
        _end_label(ax, xs[-1], ys[-1], f"{size} {ys[-1]:.2f}x")
    ax.set_xticks(all_p)
    ax.set_ylim(bottom=0)
    _style(ax, xlabel="workers p", ylabel="speedup S(p) = T_seq / T(p)", title=f"{suite} / {variant}: speedup vs ideal and Amdahl fit")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=8)
    _footer(fig, note)
    written.append(_save(fig, out_dir / f"{suite}_{variant}_speedup.png"))

    # --- efficiency ----------------------------------------------------------
    fig, ax = new_fig()
    ax.axhline(1.0, color=TEXT_SECONDARY, linewidth=1.5, linestyle=(0, (6, 4)))
    _end_label(ax, pmax, 1.0, "ideal E = 1")
    for size in sizes:
        s = [r for r in _series(rows, size) if r["efficiency"] is not None]
        if not s:
            continue
        xs = [r["workers"] for r in s]
        ys = [r["efficiency"] for r in s]
        _line(ax, xs, ys, colors[size], size)
    ax.set_xticks(all_p)
    ax.set_ylim(bottom=0)
    _style(ax, xlabel="workers p", ylabel="efficiency E(p) = S(p) / p", title=f"{suite} / {variant}: parallel efficiency")
    ax.legend(title="input size", frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=8)
    _footer(fig, note)
    written.append(_save(fig, out_dir / f"{suite}_{variant}_efficiency.png"))

    # --- Karp-Flatt ----------------------------------------------------------
    fig, ax = new_fig()
    any_kf = False
    for size in sizes:
        s = [r for r in _series(rows, size) if r["karp_flatt"] is not None]
        if not s:
            continue
        any_kf = True
        _line(ax, [r["workers"] for r in s], [r["karp_flatt"] for r in s], colors[size], size)
    ax.set_xticks([p for p in all_p if p >= 2] or all_p)
    _style(
        ax,
        xlabel="workers p",
        ylabel="experimental serial fraction e(p)",
        title=f"{suite} / {variant}: Karp–Flatt metric e = (1/S − 1/p) / (1 − 1/p)",
    )
    if any_kf:
        ax.legend(title="input size", frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=8)
    _footer(fig, note + " Rising e(p): overhead grows with p; flat e(p): fixed serial fraction.")
    written.append(_save(fig, out_dir / f"{suite}_{variant}_karpflatt.png"))
    return written


def plot_variant_comparison(
    rows: Sequence[dict[str, Any]], suite: str, size: str, out_dir: Path, note: str
) -> Path | None:
    variants = sorted({r["variant"] for r in rows if r["variant"] != "seq"})
    if len(variants) < 2:
        return None
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=150)
    fig.subplots_adjust(left=0.1, right=0.86, top=0.9, bottom=0.27)
    all_p = sorted({r["workers"] for r in rows})
    pmax = max(all_p)
    ax.plot([1, pmax], [1, pmax], color=TEXT_SECONDARY, linewidth=1.5, linestyle=(0, (6, 4)))
    _end_label(ax, pmax, pmax, "ideal S = p")
    for i, variant in enumerate(variants):
        s = sorted(
            (r for r in rows if r["variant"] == variant and r["speedup"] is not None),
            key=lambda r: r["workers"],
        )
        if not s:
            continue
        xs = [r["workers"] for r in s]
        ys = [r["speedup"] for r in s]
        _line(ax, xs, ys, SERIES[i % len(SERIES)], variant, [r["speedup_std"] or 0.0 for r in s])
        _end_label(ax, xs[-1], ys[-1], f"{ys[-1]:.2f}x")
    ax.set_xticks(all_p)
    ax.set_ylim(bottom=0)
    _style(ax, xlabel="workers p", ylabel="speedup S(p) = T_seq / T(p)", title=f"{suite} / {size}: speedup by variant")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=8)
    _footer(fig, note)
    return _save(fig, out_dir / f"{suite}_variants_speedup_{size}.png")


def _save(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def make_plots(summary_path: Path, out_dir: Path) -> list[Path]:
    rows = read_summary(summary_path)
    written: list[Path] = []
    for suite in sorted({r["suite"] for r in rows}):
        suite_rows = [r for r in rows if r["suite"] == suite]
        seq_rows = [r for r in suite_rows if r["variant"] == "seq"]
        reps = sorted({int(r["n"]) for r in suite_rows})
        note = f"Source: {summary_path.name}; n = {'/'.join(map(str, reps))} runs per point; error bars = sample std."
        for variant in sorted({r["variant"] for r in suite_rows if r["variant"] != "seq"}):
            vrows = [r for r in suite_rows if r["variant"] == variant]
            written.extend(plot_variant(vrows, seq_rows, suite, variant, out_dir, note))
        for size in _sizes(suite_rows):
            path = plot_variant_comparison(
                [r for r in suite_rows if r["size"] == size], suite, size, out_dir, note
            )
            if path is not None:
                written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot time/speedup/efficiency/Karp-Flatt from summary.csv.")
    parser.add_argument("--summary", default="results/summary.csv")
    parser.add_argument("--out", default="results/plots")
    args = parser.parse_args(argv)
    summary = Path(args.summary)
    if not summary.exists():
        print(f"error: {summary} not found; run experiments.run_matrix first", file=sys.stderr)
        return 2
    for path in make_plots(summary, Path(args.out)):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
