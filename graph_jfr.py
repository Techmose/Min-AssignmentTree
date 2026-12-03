"""
graph_jfr.py
Reads CSVs produced by JfrExtract.java and generates comparison plots.

Usage:
    pip install pandas matplotlib
    python graph_jfr.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os, sys

ALG_CSV   = "jfr_algorithms.csv"
CPU_CSV   = "jfr_cpu.csv"
STACK_CSV = "jfr_stacks.csv"
CACHE_CSV = "jfr_cache_stats.csv"

COLORS = {
    "OG_FFFF":    "#e15759",
    "OG_TFFF":    "#4e79a7",
    "MURTY":      "#59a14f",
    "FAST_CACHE": "#f28e2b",
    "LEAN":       "#76b7b2",
    "LEAN_CACHE": "#b07aa1",
}

# ── Loaders ──────────────────────────────────────────────────────────────────

def load(path, required=True):
    if not os.path.exists(path):
        if required:
            sys.exit(f"Missing {path} — run JfrExtract.java first.")
        print(f"No {path} found — skipping related plot.")
        return None
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    print(f"Loaded {len(df)} rows from {path}")
    return df


# ── Plot 1: Duration by N ─────────────────────────────────────────────────────

def plot_duration_by_n(df):
    ks = sorted(df["k"].unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(7 * len(ks), 5), sharey=False)
    if len(ks) == 1:
        axes = [axes]

    for ax, k in zip(axes, ks):
        sub = df[df["k"] == k]
        for algo, grp in sub.groupby("algorithm"):
            g = grp.sort_values("n")
            ax.plot(g["n"], g["duration_ms"], marker="o",
                    label=algo, color=COLORS.get(algo), linewidth=2)
        ax.set_title(f"k = {k:,}", fontsize=13)
        ax.set_xlabel("Matrix size (n)")
        ax.set_ylabel("Duration (ms)")
        ax.legend(); ax.grid(True, linestyle="--", alpha=0.5)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.suptitle("Algorithm Duration vs Matrix Size", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig("plot_duration_by_n.png", dpi=150)
    print("Saved: plot_duration_by_n.png")
    plt.show()


# ── Plot 2: Speedup vs Murty ──────────────────────────────────────────────────

def plot_speedup(df):
    ks = sorted(df["k"].unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(7 * len(ks), 5), sharey=True)
    if len(ks) == 1:
        axes = [axes]

    for ax, k in zip(axes, ks):
        sub = df[df["k"] == k]
        murty = (sub[sub["algorithm"] == "MURTY"][["n", "duration_ms"]]
                 .rename(columns={"duration_ms": "murty_ms"}))
        merged = sub[sub["algorithm"] != "MURTY"].merge(murty, on="n")
        merged["speedup"] = merged["murty_ms"] / merged["duration_ms"]

        for algo, grp in merged.groupby("algorithm"):
            g = grp.sort_values("n")
            ax.plot(g["n"], g["speedup"], marker="s",
                    label=algo, color=COLORS.get(algo), linewidth=2)

        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Murty baseline")
        ax.set_title(f"k = {k:,}", fontsize=13)
        ax.set_xlabel("Matrix size (n)")
        ax.set_ylabel("Speedup over Murty (×)")
        ax.legend(); ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Speedup vs Murty", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig("plot_speedup.png", dpi=150)
    print("Saved: plot_speedup.png")
    plt.show()


# ── Plot 3: CPU load ──────────────────────────────────────────────────────────

def plot_cpu(df):
    if df is None:
        return
    df = df.copy()
    df["timestamp_s"] = (df["timestamp_ms"] - df["timestamp_ms"].min()) / 1000.0
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df["timestamp_s"], df["machineTotal"] * 100,
            label="Machine total %", color="#aaa", linewidth=1)
    ax.plot(df["timestamp_s"], df["jvmUser"] * 100,
            label="JVM user %", color="#4e79a7", linewidth=1.5)
    ax.plot(df["timestamp_s"], df["jvmSystem"] * 100,
            label="JVM system %", color="#e15759", linewidth=1.5)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("CPU %")
    ax.set_title("CPU Load Over Benchmark Run", fontsize=13, fontweight="bold")
    ax.legend(); ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("plot_cpu.png", dpi=150)
    print("Saved: plot_cpu.png")
    plt.show()


# Methods to exclude — top-level entry points that aren't useful to see
EXCLUDE_METHODS = {
    ("BenchmarkJFR",        "main"),
    ("BenchmarkJFR",        "runOrderGraph"),
    ("BenchmarkJFR",        "runMurty"),
    ("OrderGraphEnumerator","enumerate"),
    ("MurtyEnumerator",     "enumerate"),
}

def _filter(df):
    mask = pd.Series([True] * len(df), index=df.index)
    for cls, mth in EXCLUDE_METHODS:
        mask &= ~((df["class"].str.endswith(cls)) & (df["method"] == mth))
    return df[mask]


# ── Plot 4: Top-N hotspot methods per algorithm (horizontal bar) ──────────────

def plot_hotspots(df, top_n=15):
    if df is None:
        return

    algos = df["algorithm"].unique()
    fig, axes = plt.subplots(1, len(algos),
                             figsize=(10 * len(algos), 6), sharey=False)
    if len(algos) == 1:
        axes = [axes]

    for ax, algo in zip(axes, sorted(algos)):
        sub = (_filter(df[df["algorithm"] == algo])
               .groupby(["class", "method"], as_index=False)["sample_count"]
               .sum())

        total = sub["sample_count"].sum()
        sub["pct"] = 100.0 * sub["sample_count"] / total
        sub["label"] = sub["class"].str.split(".").str[-1] + "." + sub["method"]
        top = sub.nlargest(top_n, "pct").sort_values("pct")

        ax.barh(top["label"], top["pct"],
                color=COLORS.get(algo, "#888"), alpha=0.85)
        ax.set_xlabel("% of execution samples")
        ax.set_title(f"{algo} — top {top_n} methods", fontsize=13, fontweight="bold")
        ax.grid(True, axis="x", linestyle="--", alpha=0.5)

        # Annotate bars with percentage
        for _, row in top.iterrows():
            ax.text(row["pct"] + 0.3, row["label"],
                    f"{row['pct']:.1f}%", va="center", fontsize=8)

    fig.suptitle("Method Hotspots by Algorithm (all n & k combined)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("plot_hotspots.png", dpi=150)
    print("Saved: plot_hotspots.png")
    plt.show()


# ── Plot 5: Hotspots per algorithm AND per n ──────────────────────────────────

def plot_hotspots_by_n(df, algo, top_n=10):
    if df is None:
        return
    sub = df[df["algorithm"] == algo]
    ns  = sorted(sub["n"].unique())

    fig, axes = plt.subplots(1, len(ns),
                             figsize=(8 * len(ns), 5), sharey=False)
    if len(ns) == 1:
        axes = [axes]

    for ax, n in zip(axes, ns):
        s = (_filter(sub[sub["n"] == n])
             .groupby(["class", "method"], as_index=False)["sample_count"].sum())
        total = s["sample_count"].sum()
        s["pct"]   = 100.0 * s["sample_count"] / total
        s["label"] = s["class"].str.split(".").str[-1] + "." + s["method"]
        top = s.nlargest(top_n, "pct").sort_values("pct")

        ax.barh(top["label"], top["pct"],
                color=COLORS.get(algo, "#888"), alpha=0.85)
        ax.set_xlabel("% samples")
        ax.set_title(f"{algo}  n={n}", fontsize=12, fontweight="bold")
        ax.grid(True, axis="x", linestyle="--", alpha=0.5)

    fig.suptitle(f"Method Hotspots — {algo} — by matrix size",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = f"plot_hotspots_{algo}_by_n.png"
    plt.savefig(out, dpi=150)
    print(f"Saved: {out}")
    plt.show()


# ── Plot 6: Cache hit rate over time (from CacheStatsEvent) ───────────────────

def cache_windows(df):
    """
    CacheStatsEvent counters are cumulative; turn each run's samples into
    per-window rates by differencing consecutive samples.
    """
    out = []
    keys = ["file", "algorithm", "n", "k"]
    for _, g in df.groupby(keys):
        g = g.sort_values("pops").copy()
        d = g[["pops", "hits", "misses", "pruned", "solves", "lookups", "probes"]].diff()
        # the first sample's window starts at zero
        d.iloc[0] = g[["pops", "hits", "misses", "pruned", "solves", "lookups", "probes"]].iloc[0]
        lookups_w = d["hits"] + d["misses"]
        g["progress_pct"]      = 100.0 * g["pops"] / g["k"]
        g["hit_rate_window"]   = 100.0 * d["hits"] / lookups_w.where(lookups_w > 0)
        g["hit_rate_cum"]      = 100.0 * g["hits"] / (g["hits"] + g["misses"]).where(lambda s: s > 0)
        g["solves_per_pop"]    = d["solves"] / d["pops"].where(d["pops"] > 0)
        g["pruned_pct_misses"] = 100.0 * d["pruned"] / d["misses"].where(d["misses"] > 0)
        g["probes_per_lookup"] = d["probes"] / d["lookups"].where(d["lookups"] > 0)
        g["gap_pct"]           = 100.0 * (g["frontier_cost"] - g["root_cost"]) / g["root_cost"]
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else df


def plot_cache_hit_rate(df):
    """
    The headline cache plot, one figure per (algorithm, k):
      left : % of lookups that hit vs. missed over the run, one line per n
             (miss % is just 100 - hit %)
      right: overall hit / miss split for the whole run, one bar per n
    """
    if df is None or df.empty:
        print("No cache-stats rows — skipping cache plots.")
        return
    df = cache_windows(df)
    cmap = plt.get_cmap("viridis")

    for algo in sorted(df["algorithm"].unique()):
        a = df[df["algorithm"] == algo]
        for k in sorted(a["k"].unique()):
            sub = a[a["k"] == k]
            ns  = sorted(sub["n"].unique())
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5),
                                           gridspec_kw={"width_ratios": [2, 1]})

            hit_tot, miss_tot = [], []
            for i, n in enumerate(ns):
                g = sub[sub["n"] == n].sort_values("pops")
                ax1.plot(g["progress_pct"], g["hit_rate_window"],
                         label=f"n={n}", color=cmap(i / max(1, len(ns) - 1)), linewidth=1.8)
                last = g.iloc[-1]
                total = last["hits"] + last["misses"]
                hit_tot.append(100.0 * last["hits"] / total if total else 0)
                miss_tot.append(100.0 - hit_tot[-1] if total else 0)

            ax1.set_xlabel("% of k solutions found")
            ax1.set_ylabel("Cache hit rate (%)  —  miss rate = 100 − this")
            ax1.set_ylim(0, 100)
            ax1.set_title("Hit rate during the run")
            ax1.legend(title="Matrix size", fontsize=9)
            ax1.grid(True, linestyle="--", alpha=0.5)

            x = range(len(ns))
            ax2.bar(x, hit_tot, color="#59a14f", label="Hit")
            ax2.bar(x, miss_tot, bottom=hit_tot, color="#e15759", label="Miss")
            for xi, h in zip(x, hit_tot):
                ax2.text(xi, h / 2, f"{h:.0f}%", ha="center", va="center",
                         color="white", fontsize=9, fontweight="bold")
            ax2.set_xticks(list(x))
            ax2.set_xticklabels([f"n={n}" for n in ns])
            ax2.set_ylim(0, 100)
            ax2.set_ylabel("% of cache lookups")
            ax2.set_title("Whole-run hit / miss split")
            ax2.legend(loc="upper right", fontsize=9)

            fig.suptitle(f"{algo} — cache hit / miss rate (k = {k:,})",
                         fontsize=14, fontweight="bold")
            plt.tight_layout()
            out = f"plot_cache_hitrate_{algo}_k{k}.png"
            plt.savefig(out, dpi=150)
            print(f"Saved: {out}")
            plt.show()


def plot_cache_stats(df):
    if df is None or df.empty:
        print("No cache-stats rows — skipping cache plots.")
        return
    df = cache_windows(df)
    cmap = plt.get_cmap("viridis")

    for algo in sorted(df["algorithm"].unique()):
        a = df[df["algorithm"] == algo]
        for k in sorted(a["k"].unique()):
            sub = a[a["k"] == k]
            ns  = sorted(sub["n"].unique())
            fig, axes = plt.subplots(2, 2, figsize=(14, 9))
            panels = [
                (axes[0, 0], "progress_pct", "hit_rate_window",   "% of k popped",         "Window hit rate (%)"),
                (axes[0, 1], "gap_pct",      "hit_rate_window",   "Frontier cost above optimum (%)", "Window hit rate (%)"),
                (axes[1, 0], "progress_pct", "solves_per_pop",    "% of k popped",         "Solves per pop (window)"),
                (axes[1, 1], "progress_pct", "pruned_pct_misses", "% of k popped",         "Pruned share of misses (%)"),
            ]
            for i, n in enumerate(ns):
                g = sub[sub["n"] == n].sort_values("pops")
                color = cmap(i / max(1, len(ns) - 1))
                for ax, x, y, _, _ in panels:
                    ax.plot(g[x], g[y], label=f"n={n}", color=color, linewidth=1.6)
            for ax, _, _, xl, yl in panels:
                ax.set_xlabel(xl); ax.set_ylabel(yl)
                ax.grid(True, linestyle="--", alpha=0.5)
            axes[0, 0].legend(title="Matrix size", fontsize=9)
            fig.suptitle(f"{algo} — cache behaviour over the run (k = {k:,})",
                         fontsize=14, fontweight="bold")
            plt.tight_layout()
            out = f"plot_cache_{algo}_k{k}.png"
            plt.savefig(out, dpi=150)
            print(f"Saved: {out}")
            plt.show()

    # one-line summary per run from its final sample
    final = df.sort_values("pops").groupby(["algorithm", "n", "k"]).tail(1)
    print("\nCache summary (final sample per run):")
    print(f"{'algorithm':<12}{'n':>4}{'k':>9}{'hit %':>8}{'pruned/miss %':>15}"
          f"{'solves':>11}{'table':>11}{'probes/lookup':>15}")
    for _, r in final.sort_values(["algorithm", "k", "n"]).iterrows():
        hm = r["hits"] + r["misses"]
        print(f"{r['algorithm']:<12}{r['n']:>4}{r['k']:>9}"
              f"{100.0 * r['hits'] / hm if hm else 0:>8.1f}"
              f"{100.0 * r['pruned'] / r['misses'] if r['misses'] else 0:>15.1f}"
              f"{r['solves']:>11}{r['table_size']:>11}"
              f"{r['probes'] / r['lookups'] if r['lookups'] else 0:>15.2f}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df_alg   = load(ALG_CSV)
    df_cpu   = load(CPU_CSV,   required=False)
    df_stack = load(STACK_CSV, required=False)
    df_cache = load(CACHE_CSV, required=False)

    plot_duration_by_n(df_alg)
    plot_speedup(df_alg)
    plot_cpu(df_cpu)
    plot_hotspots(df_stack)

    # Per-algorithm breakdown by n — edit this list to taste
    if df_stack is not None:
        for algo in df_stack["algorithm"].unique():
            plot_hotspots_by_n(df_stack, algo)

    plot_cache_hit_rate(df_cache)

    # Extra 2x2 diagnostic figure (hit rate vs cost gap, solves per pop,
    # pruned share of misses). Off by default; set True when you need it.
    SHOW_CACHE_DIAGNOSTICS = False
    if SHOW_CACHE_DIAGNOSTICS:
        plot_cache_stats(df_cache)
