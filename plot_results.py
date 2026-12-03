"""
plot_results.py — visualise OrderGraphEnumerator CSV output
============================================================
Usage:
    python plot_results.py                  # scan current directory for NxM folders
    python plot_results.py 5x5 10x10        # explicit run directories

Output:
    One PNG per run directory, saved alongside the CSVs.
    e.g.  5x5/plots_k1000_TTF.png

Each PNG contains up to 9 subplot panels:
    1. PQ size over iterations
    2. Cache size over iterations
    3. Hungarian time per iteration
    4. Cache hashing time per iteration
    5. Eviction time per iteration
    6. PQ pruning time per iteration
    7. Cache get() time per iteration
    8. Cache put() time per iteration
    9. Cache containsKey() time per iteration
   10. Cache hits over iterations (ALL mode only)

Runs sharing the same NxM directory but with different k / configTag are
plotted in separate PNGs so the filenames don't collide.
"""

import sys
import os
import re
import glob
from pathlib import Path
from itertools import groupby

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ── colour palette (colour-blind friendly) ───────────────────────────────────
PALETTE = {
    "hungarian":  "#0072B2",
    "cache":      "#E69F00",
    "eviction":   "#CC79A7",
    "pq_pruning": "#009E73",
    "get":        "#56B4E9",
    "put":        "#D55E00",
    "contains":   "#F0E442",
    "pq_size":    "#0072B2",
    "cache_size": "#E69F00",
    "hits":       "#009E73",
}

NS_TO_MS = 1e-6   # nanoseconds → milliseconds for readability


# ── helpers ───────────────────────────────────────────────────────────────────
def find_run_dirs(roots: list[str]) -> list[Path]:
    """Return all directories matching the NxM pattern under the given roots."""
    pattern = re.compile(r"^\d+x\d+$")
    dirs = []
    for root in roots:
        p = Path(root)
        if p.is_dir() and pattern.match(p.name):
            dirs.append(p)
        else:
            for child in sorted(p.iterdir()):
                if child.is_dir() and pattern.match(child.name):
                    dirs.append(child)
    return sorted(set(dirs))


def group_suffixes(run_dir: Path) -> list[str]:
    """
    Return each unique '_k{k}_{configTag}.csv' suffix present in run_dir.
    Each suffix corresponds to one enumeration run.
    """
    suffix_re = re.compile(r"(_k\d+_[A-Z]+\.csv)$")
    suffixes = set()
    for f in run_dir.iterdir():
        m = suffix_re.search(f.name)
        if m:
            suffixes.add(m.group(1))
    return sorted(suffixes)


def load_csv(run_dir: Path, stem: str, suffix: str) -> pd.DataFrame | None:
    """Load a single CSV; return None if the file doesn't exist."""
    path = run_dir / (stem + suffix)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"  [warn] could not read {path}: {e}")
        return None


def rolling_median(series: pd.Series, window: int = 25) -> pd.Series:
    """Smooth a noisy per-iteration series for readability."""
    return series.rolling(window, min_periods=1, center=True).median()


# ── per-panel plotters ────────────────────────────────────────────────────────
def plot_pq_size(ax: plt.Axes, df: pd.DataFrame) -> None:
    ax.plot(df["k"], df["size"], color=PALETTE["pq_size"], linewidth=0.8, alpha=0.7)
    ax.set_title("PQ Size")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Nodes in PQ")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))


def plot_cache_size(ax: plt.Axes, df: pd.DataFrame) -> None:
    ax.plot(df["k"], df["size"], color=PALETTE["cache_size"], linewidth=0.8, alpha=0.7)
    ax.set_title("Cache Size")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Entries")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))


def plot_single_timing(ax: plt.Axes, df: pd.DataFrame,
                       col: str, title: str, color: str) -> None:
    """Plot one timing column from timings.csv on a single axes."""
    if col not in df.columns:
        ax.set_visible(False)
        return
    smoothed = rolling_median(df[col]) * NS_TO_MS
    ax.plot(df["k"], smoothed, color=color, linewidth=1.2)
    ax.fill_between(df["k"], smoothed, alpha=0.15, color=color)
    ax.set_title(title + " (smoothed)")
    ax.set_xlabel("Iteration (k)")
    ax.set_ylabel("Time (ms)")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.3f}"))


def plot_single_cache_op(ax: plt.Axes, df: pd.DataFrame | None,
                         col: str, title: str, color: str) -> None:
    """Plot one cache-op timing CSV on a single axes."""
    if df is None or col not in df.columns:
        ax.set_visible(False)
        return
    smoothed = rolling_median(df[col]) * NS_TO_MS
    ax.plot(df["k"], smoothed, color=color, linewidth=1.2)
    ax.fill_between(df["k"], smoothed, alpha=0.15, color=color)
    ax.set_title(title + " (smoothed)")
    ax.set_xlabel("Iteration (k)")
    ax.set_ylabel("Time (ms)")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:.3f}"))


def plot_cache_hits(ax: plt.Axes, df: pd.DataFrame) -> None:
    """
    cacheHits.csv has one row per child node evaluated, not per iteration.
    Plot cumulative hits over iteration (k column).
    """
    # 'hits' is already a running total emitted by the Java logger
    ax.plot(df["k"], df["hits"], color=PALETTE["hits"], linewidth=0.8, alpha=0.8)
    ax.set_title("Cumulative Cache Hits (ALL mode)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cumulative Hits")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))


# ── main per-run plotter ──────────────────────────────────────────────────────

# All timing panels in display order.
# Each entry: (csv_stem_or_None, col, title, palette_key, is_cache_op)
#   is_cache_op=True  → data comes from a dedicated per-op CSV (get/put/contains)
#   is_cache_op=False → data comes from timings.csv
TIMING_PANELS = [
    (None,              "hungarian_time",   "Hungarian Time",        "hungarian",  False),
    (None,              "cache_time",       "Cache Hashing Time",    "cache",      False),
    (None,              "eviction_time",    "Eviction Time",         "eviction",   False),
    (None,              "pq_eviction_time", "PQ Pruning Time",       "pq_pruning", False),
    ("cacheGetTime",    "get_time_ns",      "Cache get() Time",      "get",        True),
    ("cachePutTime",    "put_time_ns",      "Cache put() Time",      "put",        True),
    ("cacheContainsTime","contains_time_ns","Cache containsKey() Time","contains", True),
]


def plot_run(run_dir: Path, suffix: str) -> None:
    # strip leading underscore and trailing .csv for the tag label
    tag = suffix.lstrip("_").removesuffix(".csv")   # e.g. "k1000_TTF"

    pq_df       = load_csv(run_dir, "pqSize",           suffix)
    cache_df    = load_csv(run_dir, "cacheSize",         suffix)
    timing_df   = load_csv(run_dir, "timings",           suffix)
    hits_df     = load_csv(run_dir, "cacheHits",         suffix)

    # load per-op CSVs keyed by stem
    op_dfs: dict[str, pd.DataFrame | None] = {
        "cacheGetTime":     load_csv(run_dir, "cacheGetTime",      suffix),
        "cachePutTime":     load_csv(run_dir, "cachePutTime",      suffix),
        "cacheContainsTime":load_csv(run_dir, "cacheContainsTime", suffix),
    }

    # build panel list — each timing column becomes its own panel if data exists
    panels: list[tuple] = []

    if pq_df is not None:
        panels.append(("pq_size", None, None, None, None))
    if cache_df is not None:
        panels.append(("cache_size", None, None, None, None))

    for stem, col, title, palette_key, is_cache_op in TIMING_PANELS:
        if is_cache_op:
            df = op_dfs.get(stem)
            has_data = df is not None and col in df.columns
        else:
            df = timing_df
            has_data = df is not None and col in df.columns
        if has_data:
            panels.append(("timing", stem, col, title, palette_key))

    if hits_df is not None:
        panels.append(("hits", None, None, None, None))

    if not panels:
        print(f"  [skip] no recognisable CSVs for suffix {suffix}")
        return

    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(11, 3.2 * n), constrained_layout=True)
    if n == 1:
        axes = [axes]

    title_str = f"{run_dir.name}  —  {tag}"
    fig.suptitle(title_str, fontsize=13, fontweight="bold")

    for ax, (kind, stem, col, title, palette_key) in zip(axes, panels):
        if kind == "pq_size":
            plot_pq_size(ax, pq_df)
        elif kind == "cache_size":
            plot_cache_size(ax, cache_df)
        elif kind == "timing":
            color = PALETTE[palette_key]
            if stem is None:
                # column lives in timings.csv
                plot_single_timing(ax, timing_df, col, title, color)
            else:
                # column lives in a dedicated per-op CSV
                plot_single_cache_op(ax, op_dfs[stem], col, title, color)
        elif kind == "hits":
            plot_cache_hits(ax, hits_df)

    out_path = run_dir / f"plots_{tag}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {out_path}")


# ── entry point ───────────────────────────────────────────────────────────────
def main() -> None:
    roots = sys.argv[1:] if len(sys.argv) > 1 else ["."]
    run_dirs = find_run_dirs(roots)

    if not run_dirs:
        print("No NxM directories found.  Pass directory paths as arguments, "
              "or run from the folder that contains them.")
        sys.exit(1)

    for run_dir in run_dirs:
        suffixes = group_suffixes(run_dir)
        if not suffixes:
            print(f"{run_dir}: no CSV files found, skipping")
            continue
        print(f"{run_dir}: {len(suffixes)} run(s)")
        for suffix in suffixes:
            plot_run(run_dir, suffix)


if __name__ == "__main__":
    main()
