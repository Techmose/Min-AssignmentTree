"""
plot_sparse.py
Reads sparse_results.csv (from BenchmarkSparse.java) and plots, against
density, averaged over seeds:
  1. FAST_CACHE cache hit rate
  2. speedup of FAST_CACHE over JavaFastmurty (>1 = cache is faster)
  3. solves per solution found, FAST_CACHE vs JavaFastmurty

Hollow markers = the top-k ran out of fully allowed assignments and had
to include ones that use forbidden cells (see allowed_only_in_topk).

Usage:
    pip install pandas matplotlib
    python plot_sparse.py
"""

import os, sys
import pandas as pd
import matplotlib.pyplot as plt

CSV = "sparse_results.csv"
OUT = "plot_sparse.png"

if not os.path.exists(CSV):
    sys.exit(f"Missing {CSV} — run BenchmarkSparse first.")

df = pd.read_csv(CSV)
df["exhausted"] = df["allowed_only_in_topk"] < df["k"]
df["fc_solves_per_sol"] = df["solves"] / df["k"]
df["fm_solves_per_sol"] = df["fastmurty_solves"] / df["k"]

if (~df["costs_match"]).any():
    print("WARNING: FAST_CACHE and JavaFastmurty returned different costs for:")
    print(df.loc[~df["costs_match"], ["n", "density", "seed"]].to_string(index=False))

g = (df.groupby(["n", "density"], as_index=False)
       .agg(hit=("hit_rate_pct", "mean"), hit_min=("hit_rate_pct", "min"), hit_max=("hit_rate_pct", "max"),
            speedup=("speedup", "mean"),
            fc_sps=("fc_solves_per_sol", "mean"), fm_sps=("fm_solves_per_sol", "mean"),
            exhausted=("exhausted", "any")))

ns = sorted(g["n"].unique())
cmap = plt.get_cmap("viridis")
color = {n: cmap(i / max(1, len(ns) - 1)) for i, n in enumerate(ns)}
k = int(df["k"].iloc[0])

fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

def series(ax, n, y, style="-", label=None, err=None):
    s = g[g["n"] == n].sort_values("density", ascending=False)
    x = s["density"] * 100
    ax.plot(x, s[y], style, color=color[n], linewidth=2, label=label)
    if err is not None:
        ax.fill_between(x, s[err[0]], s[err[1]], color=color[n], alpha=0.15, linewidth=0)
    full = s[~s["exhausted"]]
    ex = s[s["exhausted"]]
    ax.scatter(full["density"] * 100, full[y], color=color[n], s=40, zorder=3)
    ax.scatter(ex["density"] * 100, ex[y], facecolors="white", edgecolors=color[n], s=40, zorder=3, linewidths=1.5)

ax = axes[0]
for n in ns:
    series(ax, n, "hit", label=f"n={n}", err=("hit_min", "hit_max"))
ax.set_ylim(0, 100)
ax.set_ylabel("FAST_CACHE hit rate (%)")
ax.set_title("Cache hit rate  (band = min–max over seeds)")

ax = axes[1]
for n in ns:
    series(ax, n, "speedup", label=f"n={n}")
ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
ax.set_ylabel("JavaFastmurty time / FAST_CACHE time")
ax.set_title("Speedup of the cache  (above 1 = cache faster)")

ax = axes[2]
for n in ns:
    series(ax, n, "fc_sps", "-", label=f"n={n} FAST_CACHE")
    series(ax, n, "fm_sps", ":", label=f"n={n} JavaFastmurty")
ax.set_ylabel("Solves per solution found")
ax.set_title("Work done  (solid = cache, dotted = no cache)")

for ax in axes:
    ax.set_xlabel("Density (% of cells allowed)")
    ax.invert_xaxis()   # dense on the left, sparse on the right
    ax.grid(True, linestyle="--", alpha=0.5)
axes[0].legend(title="Matrix size", fontsize=9)
axes[2].legend(fontsize=8, ncol=2)

fig.suptitle(f"Sparse vs dense — FAST_CACHE vs JavaFastmurty (k = {k:,}, mean of {df['seed'].nunique()} seeds; "
             "hollow = top-k ran out of fully allowed assignments)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT, dpi=150)
print(f"Saved: {OUT}")

print("\nMean over seeds:")
print(g[["n", "density", "hit", "speedup", "fc_sps", "fm_sps", "exhausted"]]
      .sort_values(["n", "density"], ascending=[True, False])
      .round(2).to_string(index=False))

if os.environ.get("MPLBACKEND", "").lower() != "agg":
    plt.show()
