"""Draw the README charts from the CSV files in docs/results.

    python -m lecarcache.bench.plots

Every chart comes in a light and a dark version. A policy keeps its colour in all
of them.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..policies import make_policy
from .simulate import simulate
from .workloads import BLOCK, PHASE, make_workload

RESULTS = Path("docs/results")
IMAGES = Path("docs/images")

POLICIES = ("lru", "lfu", "lecar", "arc", "learned")
LABELS = {"lru": "LRU", "lfu": "LFU", "lecar": "LeCaR", "arc": "ARC", "learned": "Learned"}
WORKLOAD_TITLES = {
    "zipfian": "Zipfian",
    "scan_heavy": "Scan-heavy",
    "bursty": "Bursty",
    "phase_shift": "Phase-shifting",
}
THEMES: Dict[str, Dict[str, object]] = {
    "light": {
        "surface": "#ffffff", "ink": "#191919", "muted": "#666666",
        "grid": "#e7e7e7", "axis": "#c2c2c2",
        "series": dict(zip(POLICIES, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"))),
    },
    "dark": {
        "surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c",
        "grid": "#303030", "axis": "#474747",
        "series": dict(zip(POLICIES, ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"))),
    },
}


def _style(theme: Dict[str, object]) -> None:
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 11,
        "figure.facecolor": theme["surface"], "axes.facecolor": theme["surface"],
        "savefig.facecolor": theme["surface"],
        "text.color": theme["ink"], "axes.labelcolor": theme["muted"],
        "xtick.color": theme["muted"], "ytick.color": theme["muted"],
        "axes.edgecolor": theme["axis"], "grid.color": theme["grid"], "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.axisbelow": True,
    })


def _save(figure: plt.Figure, name: str, mode: str) -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    figure.savefig(IMAGES / f"{name}-{mode}.png", dpi=170)
    plt.close(figure)


def _bars(axis: plt.Axes, values: List[float], theme: Dict[str, object], text: str) -> None:
    rows = np.arange(len(POLICIES))
    axis.barh(rows, values, height=0.62, color=[theme["series"][p] for p in POLICIES])
    axis.set_yticks(rows)
    axis.set_yticklabels([LABELS[p] for p in POLICIES], color=theme["ink"])
    axis.invert_yaxis()
    axis.spines["bottom"].set_visible(False)
    axis.set_xticks([])
    for row, value in zip(rows, values):
        # The patch keeps the Belady line from running through the number.
        axis.annotate(text.format(value), (value, row), xytext=(5, 0), textcoords="offset points",
                      va="center", color=theme["ink"], zorder=3,
                      bbox={"facecolor": theme["surface"], "edgecolor": "none", "pad": 1.2})


def hit_ratio_chart(mode: str, cache_size: int = 500) -> None:
    theme = THEMES[mode]
    _style(theme)
    table = pd.read_csv(RESULTS / "simulation.csv").query("cache_size == @cache_size")
    mean = table.groupby(["workload", "policy"]).hit_ratio.mean() * 100
    figure, axes = plt.subplots(2, 2, figsize=(9.6, 5.6), sharex=True)
    for axis, (workload, title) in zip(axes.flat, WORKLOAD_TITLES.items()):
        _bars(axis, [mean[workload, p] for p in POLICIES], theme, "{:.1f}%")
        best = mean[workload, "belady"]
        axis.axvline(best, color=theme["muted"], linewidth=1.5, linestyle=(0, (6, 4)), zorder=0)
        axis.text(best, -0.72, f"Belady {best:.1f}%", ha="center", color=theme["muted"], fontsize=9.5)
        axis.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=18)
    axes[0, 0].set_xlim(0, 92)
    figure.tight_layout(h_pad=2.0, w_pad=3.0)
    _save(figure, "hit-ratio", mode)


def adaptation_chart(mode: str, cache_size: int = 500, window: int = 1_000) -> None:
    theme = THEMES[mode]
    _style(theme)
    trace = make_workload("phase_shift", seed=0)
    runs = {
        name: simulate(trace, make_policy(name, cache_size), accuracy=False, window=window)
        for name in ("lru", "lfu", "lecar")
    }
    x = np.arange(1, len(trace) // window + 1) * window / 1000
    # Scans fill the end of each block, so only whole blocks give comparable hit ratios.
    per_block = BLOCK // window
    block_middles = (np.arange(len(trace) // BLOCK) + 0.5) * BLOCK / 1000
    figure, (weights, ratios) = plt.subplots(
        2, 1, figsize=(9.6, 5.4), sharex=True, gridspec_kw={"height_ratios": [2, 3]}
    )
    names = [WORKLOAD_TITLES[w] for w in ("zipfian", "scan_heavy", "bursty")]
    phase = PHASE / 1000
    for index in range(int(np.ceil(x[-1] / phase))):
        for axis in (weights, ratios):
            if index:
                axis.axvline(index * phase, color=theme["axis"], linewidth=0.8)
        weights.text(index * phase + phase / 2, 1.06, names[index % 3], ha="center",
                     color=theme["muted"], fontsize=10)

    w_lru = np.array(runs["lecar"].window_w_lru)
    weights.axhline(0.5, color=theme["axis"], linewidth=0.8)
    for name, side in (("lfu", w_lru < 0.5), ("lru", w_lru >= 0.5)):
        weights.fill_between(x, 0.5, w_lru, where=side, interpolate=True, linewidth=0,
                             color=theme["series"][name], alpha=0.25)
    weights.plot(x, w_lru, color=theme["ink"], linewidth=1.6)
    weights.set_ylim(0, 1)
    weights.set_yticks([0, 0.5, 1])
    weights.set_yticklabels(["all LFU", "even", "all LRU"])
    weights.set_title("What LeCaR trusts", loc="left", fontweight="bold", fontsize=12, pad=24)

    for name, run in runs.items():
        hit_ratio = np.reshape(run.window_hit_ratios, (-1, per_block)).mean(axis=1) * 100
        ratios.plot(block_middles, hit_ratio, color=theme["series"][name],
                    linewidth=2.2 if name == "lecar" else 1.6, label=LABELS[name],
                    zorder=3 if name == "lecar" else 2)
    ratios.set_ylim(0, 100)
    ratios.set_yticks([0, 25, 50, 75, 100])
    ratios.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ratios.grid(axis="y")
    ratios.set_xlim(0, x[-1])
    ratios.set_xlabel("Requests (thousands)")
    ratios.set_title(f"Hit ratio per {BLOCK:,} requests", loc="left", fontweight="bold", fontsize=12)
    ratios.legend(loc="upper right", bbox_to_anchor=(1, 1.16), ncol=3, frameon=False,
                  labelcolor=theme["ink"])
    figure.tight_layout(h_pad=1.6)
    _save(figure, "adaptation", mode)


def latency_chart(mode: str) -> None:
    theme = THEMES[mode]
    _style(theme)
    mean = pd.read_csv(RESULTS / "latency.csv").groupby(["workload", "policy"]).mean_ms.mean()
    workloads = [w for w in WORKLOAD_TITLES if w in mean.index.get_level_values(0)]
    figure, axes = plt.subplots(1, len(workloads), figsize=(9.6, 2.9), sharex=True, sharey=True,
                                squeeze=False)
    axes = axes[0]
    for axis, workload in zip(axes, workloads):
        _bars(axis, [mean[workload, p] for p in POLICIES], theme, "{:.2f} ms")
        axis.set_title(WORKLOAD_TITLES[workload], loc="left", fontweight="bold", fontsize=12)
    axes[0].set_ylim(len(POLICIES) - 0.5, -0.5)
    axes[0].set_xlim(0, mean.max() * 1.32)
    figure.tight_layout(w_pad=2.0)
    _save(figure, "latency", mode)


def main(argv: Optional[Sequence[str]] = None) -> None:
    argparse.ArgumentParser(description="Redraw the README charts.").parse_args(argv)
    for mode in THEMES:
        hit_ratio_chart(mode)
        adaptation_chart(mode)
        if (RESULTS / "latency.csv").exists():
            latency_chart(mode)
    print(f"charts written to {IMAGES}")


if __name__ == "__main__":
    main()
