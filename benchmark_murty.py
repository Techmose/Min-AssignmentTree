#!/usr/bin/env python3
"""
benchmark_murty.py -- times several Java enumerators vs fastmurty and plots time vs n.

  Plot 1: n = 5..10,                k = n!
  Plot 2: n = 20, 30, 40, 50, 60,   k = 10,000
  Plot 3: n = 20, 30, 40, 50, 60,   k = 100,000
  Plot 4: n = 100, 500, 1000, 3000, k = 1000

For each n, every Java class in JAVA_CLASSES (each its own JVM process)
and the fastmurty run (in this Python process) execute CONCURRENTLY on
different cores, so each n costs the slowest run's time instead of the sum. Pass
--sequential to get the old one-after-the-other behaviour (cleanest
timings, since the two runs can't compete for cache / memory bandwidth).

Each CSV also gets <class>_hits, <class>_misses and <class>_hit_pct columns
for every class with public cacheHits / cacheMisses fields (counts from the
last repeat), and each test set gets a timing_*_hitrate.png plot of them.

Put this next to compare_murty.py and your .java files, then run:
    python benchmark_murty.py --java-src . --fastmurty "fast murty"
"""

import argparse
import math
import os
import subprocess
import tempfile
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_murty import build_java, load_fastmurty, run_fastmurty

# Exact Java class names (must match `public class ...` in each .java file).
# Each one is built into its own folder with its own CompareDriver.
#
# An entry can also set public fields on the enumerator before each run:
#   "LeanMurty:useCache=true"            -> label "LeanMurty(useCache=true)"
#   "LeanMurty:useCache=true,verify=false"
JAVA_CLASSES = [
    "FastCacheEnumerator",
    "JavaFastmurty",
    "LeanMurty",
    "LeanMurty:useCache=true",   # LeanMurty's cache is off by default
]


def parse_java_entry(entry):
    """'Class:a=1,b=2' -> ('Class', {'a': '1', 'b': '2'}, 'Class(a=1+b=2)')."""
    cls, _, opts = entry.partition(":")
    settings = dict(o.split("=", 1) for o in opts.split(",") if o) if opts else {}
    label = cls + (f"({'+'.join(f'{k}={v}' for k, v in settings.items())})" if settings else "")
    return cls.strip(), settings, label


def start_java(build_dir, matrix_path, k, repeats):
    """Launch the Java run in the background and return immediately."""
    cmd = ["java", "-cp", build_dir, "CompareDriver", matrix_path, str(k), str(repeats)]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def finish_java(proc, deadline):
    """Wait for a Java run started by start_java; same results as the old run_java_timed."""
    remaining = max(0.0, deadline - time.monotonic())
    try:
        out, err = proc.communicate(timeout=remaining)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise
    if proc.returncode != 0:
        raise RuntimeError(err.strip().splitlines()[-1] if err.strip() else "java failed")
    times, costs, stats = [], [], None
    for line in out.splitlines():
        if line.startswith("TIME "):
            times.append(int(line.split()[1]) * 1e-9)
        elif line.startswith("SOL "):
            costs.append(int(line.split()[1]))
        elif line.startswith("STATS "):
            _, hits, misses = line.split()
            if int(hits) + int(misses) > 0:   # 0/0 = cache switched off (e.g. LeanMurty default)
                stats = (int(hits), int(misses))
    return min(times), costs, stats


def hit_pct(stats):
    if stats is None or stats[0] + stats[1] == 0:
        return float("nan")
    return 100.0 * stats[0] / (stats[0] + stats[1])


def collect_java(proc, deadline, timeout):
    """finish_java, but turns failures into (nan, None, None) plus a message, like before."""
    try:
        jt, jcosts, stats = finish_java(proc, deadline)
        msg = f"{jt:.4f} s"
        if stats is not None:
            msg += f"  (cache hits {stats[0]:,}, misses {stats[1]:,}, {hit_pct(stats):.1f}% hit)"
        return jt, jcosts, msg, stats
    except subprocess.TimeoutExpired:
        return float("nan"), None, f"timed out after {timeout} s", None
    except Exception as e:
        return float("nan"), None, f"failed ({e})", None


def benchmark(ns, k_of_n, build_dirs, matrix_dir, fm, args, title):
    """
    Returns (results, cache):
      results = {name: [time per n]} for every Java class plus "fastmurty"
      cache   = {class: [(hits, misses) or None per n]} for every Java class
    """
    results = {name: [] for name in list(build_dirs) + ["fastmurty"]}
    cache = {name: [] for name in build_dirs}
    for n in ns:
        k = k_of_n(n)
        rng = np.random.default_rng(args.seed + n)
        C = rng.integers(args.min_cost, args.max_cost + 1, size=(n, n), dtype=np.int64)
        matrix_path = os.path.join(matrix_dir, f"matrix_{n}.txt")
        np.savetxt(matrix_path, C, fmt="%d")
        print(f"[{title}] n={n} k={k}", flush=True)
        wall0 = time.monotonic()

        # start every Java class at once (or one at a time with --sequential)
        java_results = {}
        procs = {}
        for cls, bdir in build_dirs.items():
            proc = start_java(bdir, matrix_path, k, args.repeats)
            deadline = time.monotonic() + args.timeout
            if args.sequential:
                java_results[cls] = collect_java(proc, deadline, args.timeout)
            else:
                procs[cls] = (proc, deadline)

        # fastmurty runs here while the JVMs are busy
        ft, fcosts = float("nan"), None
        try:
            sols, times, _ = run_fastmurty(fm, C, k, args.repeats)
            ft = min(times)
            fcosts = [c for c, _ in sols]
            fm_msg = f"{ft:.4f} s"
        except (Exception, SystemExit) as e:
            fm_msg = f"failed ({e})"

        for cls, (proc, deadline) in procs.items():
            java_results[cls] = collect_java(proc, deadline, args.timeout)

        width = max(len(name) for name in results)
        for cls, (jt, jcosts, msg, stats) in java_results.items():
            check = ""
            if jcosts is not None and fcosts is not None:
                check = "  (costs match)" if jcosts == fcosts else "  WARNING: costs differ from fastmurty"
            print(f"    {cls:<{width}} : {msg}{check}")
            results[cls].append(jt)
            cache[cls].append(stats)
        print(f"    {'fastmurty':<{width}} : {fm_msg}")
        print(f"    {'wall':<{width}} : {time.monotonic() - wall0:.4f} s")
        results["fastmurty"].append(ft)
    return results, cache


def plot(ns, results, title, path, log_y, log_x=False):
    plt.figure(figsize=(8, 5))
    markers = "os^Dvx*+"
    for i, (name, times) in enumerate(results.items()):
        label = "fastmurty (C)" if name == "fastmurty" else f"{name} (Java)"
        plt.plot(ns, times, markers[i % len(markers)] + "-", label=label)
    plt.xlabel("n")
    plt.ylabel("enumeration time (s)")
    if log_y:
        plt.yscale("log")
    if log_x:
        plt.xscale("log")
    plt.xticks(ns, [str(n) for n in ns])
    plt.minorticks_off()
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved {path}")


def cached_classes(cache):
    """Classes that reported cache stats for at least one n."""
    return [cls for cls, per_n in cache.items() if any(s is not None for s in per_n)]


def save_csv(path, ns, ks, results, cache):
    names = list(results)
    with_cache = cached_classes(cache)
    header = ["n", "k"] + [f"{name}_s" for name in names]
    for cls in with_cache:
        header += [f"{cls}_hits", f"{cls}_misses", f"{cls}_hit_pct"]
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        for i, (n, k) in enumerate(zip(ns, ks)):
            row = [str(n), str(k)] + [str(results[name][i]) for name in names]
            for cls in with_cache:
                s = cache[cls][i]
                row += ["", "", ""] if s is None else [str(s[0]), str(s[1]), f"{hit_pct(s):.2f}"]
            f.write(",".join(row) + "\n")
    print(f"saved {path}")


def plot_hit_rate(ns, cache, title, path, log_x=False):
    with_cache = cached_classes(cache)
    if not with_cache:
        return
    plt.figure(figsize=(8, 5))
    markers = "os^Dvx*+"
    for i, cls in enumerate(with_cache):
        plt.plot(ns, [hit_pct(s) for s in cache[cls]], markers[i % len(markers)] + "-", label=cls)
    plt.xlabel("n")
    plt.ylabel("cache hit rate (%)")
    plt.ylim(0, 100)
    if log_x:
        plt.xscale("log")
    plt.xticks(ns, [str(n) for n in ns])
    plt.minorticks_off()
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--java-src", default=".")
    p.add_argument("--fastmurty", default="fastmurty")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-cost", type=int, default=1)
    p.add_argument("--max-cost", type=int, default=100)
    p.add_argument("--timeout", type=int, default=3600, help="seconds per Java run")
    p.add_argument("--out", default=".", help="folder for plots and CSVs")
    p.add_argument("--sequential", action="store_true",
                   help="run the Java classes one after another (fastmurty after them)")
    args = p.parse_args()

    fm = load_fastmurty(args.fastmurty)
    os.makedirs(args.out, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        # one build folder per class, so each gets its own CompareDriver
        build_dirs = {}
        for entry in JAVA_CLASSES:
            cls, settings, label = parse_java_entry(entry)
            bdir = os.path.join(tmp, label)
            os.makedirs(bdir)
            build_java(args.java_src, bdir, cls, settings)
            build_dirs[label] = bdir

        # Plot 1: n = 5..10, k = n!
        ns1 = list(range(5, 11))
        r1, c1 = benchmark(ns1, math.factorial, build_dirs, tmp, fm, args, "small")
        save_csv(os.path.join(args.out, "timing_small.csv"), ns1, [math.factorial(n) for n in ns1], r1, c1)
        plot(ns1, r1, "Time vs n  (k = n!)", os.path.join(args.out, "timing_small.png"), log_y=True)
        plot_hit_rate(ns1, c1, "Cache hit rate vs n  (k = n!)", os.path.join(args.out, "timing_small_hitrate.png"))

        # Plots 2 and 3: n = 20..60 in steps of 10; k = 10,000 and k = 100,000
        ns_mid = list(range(20, 61, 10))
        for k_mid in (10_000, 100_000):
            r_mid, c_mid = benchmark(ns_mid, lambda n, k=k_mid: k, build_dirs, tmp, fm, args, f"medium k={k_mid}")
            save_csv(os.path.join(args.out, f"timing_medium_k{k_mid}.csv"), ns_mid, [k_mid] * len(ns_mid), r_mid, c_mid)
            plot(ns_mid, r_mid, f"Time vs n  (k = {k_mid:,})",
                 os.path.join(args.out, f"timing_medium_k{k_mid}.png"), log_y=False)
            plot_hit_rate(ns_mid, c_mid, f"Cache hit rate vs n  (k = {k_mid:,})",
                          os.path.join(args.out, f"timing_medium_k{k_mid}_hitrate.png"))

        # Plot 4: n = 100, 500, 1000, 3000; k = 1000
        ns2 = [100, 500, 1000, 3000]
        r2, c2 = benchmark(ns2, lambda n: 1000, build_dirs, tmp, fm, args, "large")
        save_csv(os.path.join(args.out, "timing_large.csv"), ns2, [1000] * len(ns2), r2, c2)
        plot(ns2, r2, "Time vs n  (k = 1000)",
             os.path.join(args.out, "timing_large.png"), log_y=True, log_x=True)
        plot_hit_rate(ns2, c2, "Cache hit rate vs n  (k = 1000)",
                      os.path.join(args.out, "timing_large_hitrate.png"), log_x=True)

if __name__ == "__main__":
    main()
