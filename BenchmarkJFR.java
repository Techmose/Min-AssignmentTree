import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.Duration;
import java.util.List;
import jdk.jfr.*;

// Custom marker event — shows up on JMC timeline
@Label("Algorithm Run")
@Category("Benchmark")
class AlgorithmEvent extends Event {
    @Label("Algorithm") String algorithm;
    @Label("N")         int n;
    @Label("K")         int k;
}

/**
 * Cumulative cache counters, sampled every statsInterval pops of one
 * FastCacheEnumerator run (plus one final sample). Because the counters
 * are cumulative, the hit rate for any window is
 *   (hits[t] - hits[t-1]) / ((hits[t] - hits[t-1]) + (misses[t] - misses[t-1])).
 * No stack trace is recorded, so each event is cheap.
 */
@Label("Cache Stats")
@Category("Benchmark")
@StackTrace(false)
class CacheStatsEvent extends Event {
    @Label("Algorithm")           String  algorithm;
    @Label("N")                   int     n;
    @Label("K")                   int     k;
    @Label("Elapsed (ms)")        double  elapsedMs;      // since the enumerator was built
    @Label("Pops")                int     pops;           // solutions emitted so far
    @Label("Cache Hits")          long    hits;
    @Label("Cache Misses")        long    misses;
    @Label("Pruned Children")     long    pruned;         // misses whose solve was cut by the cost bound / infeasible
    @Label("Skipped Infeasible")  long    skipped;
    @Label("Solves")              long    solves;         // root + incremental solveStep calls
    @Label("Table Size")          long    tableSize;
    @Label("Table Lookups")       long    lookups;
    @Label("Table Probes")        long    probes;
    @Label("Hash Collisions")     long    hashCollisions;
    @Label("Root Cost")           int     rootCost;       // optimum, for cost-gap plots
    @Label("Frontier Cost")       int     frontierCost;   // cost of the most recently popped solution
    @Label("Worst Kept Cost")     int     worstKeptCost;  // pq.peekMax(), -1 if empty
    @Label("Queue Size")          int     queueSize;
    @Label("Final Sample")        boolean finalSample;
}

/**
 * JFR-profiled benchmark. Every contender run is wrapped in an
 * AlgorithmEvent labelled with the contender's name, n and k, so each
 * run shows up as its own span on the JMC timeline. FastCacheEnumerator
 * runs and LeanMurty runs with useCache on additionally emit
 * CacheStatsEvent samples during the run.
 *
 * Uses the same Enumerator interface and Contender class as Benchmark.java
 * (compile the two together).
 */
public class BenchmarkJFR {

    static final int   MAX_N       = 40;
    static final int[] N_VALUES    = buildNValues(MAX_N);
    static final int[] K_VALUES    = { 100000, 200000 };
    static final long  SEED        = 42L;
    static final int   COST_RANGE  = 999999; // restore realistic range

    // CacheStatsEvent samples per run (approximately); interval = k / this
    static final int   CACHE_STATS_SAMPLES = 200;
    static final int   CACHE_STATS_MIN_INTERVAL = 64;

    // =========================================================================
    // CONFIGURE: enumerators to profile. Label = "Algorithm" field in JMC.
    // =========================================================================
    static final List<Contender> CONTENDERS = List.of(
        new Contender("MURTY",      JavaFastmurty::new),
        new Contender("FAST_CACHE", FastCacheEnumerator::new),
        new Contender("LEAN",       LeanMurty::new),               // LeanMurty, cache off (its default)
        new Contender("LEAN_CACHE", p -> {                         // LeanMurty, cache on
            LeanMurty lm = new LeanMurty(p);
            lm.useCache = true;
            return lm;
        })
        // new Contender("OTHER",   OrderGraphEXPEnumerator::new),
        // new Contender("OG_FFFF", p -> new OrderGraphEnumerator(p,
        //         new EnumeratorConfig(false, false, false, LoggingMode.NONE))),
        // new Contender("OG_TFFF", p -> new OrderGraphEnumerator(p,
        //         new EnumeratorConfig(true, false, false, LoggingMode.NONE)))
    );

    static int[] buildNValues(int maxN) {
        java.util.List<Integer> vals = new java.util.ArrayList<>();
        for (int n = 20; n <= maxN; n += 5)
            vals.add(n);
        return vals.stream().mapToInt(Integer::intValue).toArray();
    }

    public static void main(String[] args) throws IOException {

        Recording rec = new Recording();
        rec.enable("jdk.ExecutionSample")   .withPeriod(Duration.ofMillis(1)); // finer sampling
        rec.enable("jdk.NativeMethodSample").withPeriod(Duration.ofMillis(1));
        rec.enable("jdk.CPULoad")           .withPeriod(Duration.ofMillis(100));
        rec.enable("jdk.ThreadCPULoad")     .withPeriod(Duration.ofMillis(100));
        // was "jdk.MemoryAllocationSample", which is not a JFR event (nothing was recorded)
        rec.enable("jdk.ObjectAllocationSample").with("throttle", "150/s");
        rec.enable("jdk.GarbageCollection");
        rec.enable("jdk.GCPhasePause");     // see GC pauses on timeline
        rec.enable(AlgorithmEvent.class);
        rec.enable(CacheStatsEvent.class);

        rec.start();

        for (int n : N_VALUES) {
            int[][] matrix = Benchmark.randomMatrix(n, COST_RANGE, SEED);
            AssignmentProblem problem = new AssignmentProblem(matrix);
            System.out.printf("--- n=%d ---%n", n);

            for (int k : K_VALUES) {
                System.out.printf("  k=%d%n", k);
                for (Contender c : CONTENDERS)
                    run(c, problem, n, k);
            }
        }

        rec.stop();
        Path dir = Paths.get("JFR");
        Files.createDirectories(dir);   // dump() fails if the folder is missing
        rec.dump(dir.resolve("benchmark_full_" + System.currentTimeMillis() + ".jfr"));
        rec.close();
    }

    /**
     * The one run method. Construction is inside the event span, same as
     * the old per-enumerator methods, so JMC shows setup + enumeration.
     */
    static void run(Contender c, AssignmentProblem problem, int n, int k) {
        AlgorithmEvent e = new AlgorithmEvent();
        e.algorithm = c.label;
        e.n = n;
        e.k = k;
        e.begin();

        Enumerator enumerator = c.factory.apply(problem);
        if (enumerator instanceof FastCacheEnumerator fc)
            attachCacheStats(fc, c.label, n, k);
        else if (enumerator instanceof LeanMurty lm && lm.useCache)
            attachCacheStats(lm, c.label, n, k);
        enumerator.enumerate(k);
        enumerator = null;

        e.commit(); // marks end on timeline
    }

    static int statsInterval(int k) {
        return Math.max(CACHE_STATS_MIN_INTERVAL, k / CACHE_STATS_SAMPLES);
    }

    /** FastCacheEnumerator: emits a CacheStatsEvent every ~k/CACHE_STATS_SAMPLES pops, plus a final one. */
    static void attachCacheStats(FastCacheEnumerator fc, String label, int n, int k) {
        final long t0 = System.nanoTime();
        fc.statsInterval = statsInterval(k);
        fc.statsListener = (en, pops, frontierCost, worstKeptCost, queueSize, last) ->
            commitCacheStats(label, n, k, t0, pops,
                en.cacheHits, en.cacheMisses, en.prunedChildren, en.skippedInfeasible, en.totalCalls,
                en.tableSize(), en.tableLookups(), en.tableProbes(), en.tableHashCollisions(),
                en.rootCost, frontierCost, worstKeptCost, queueSize, last);
    }

    /**
     * LeanMurty (useCache on): same event. "skipped" carries its infeasible
     * children and "solves" its augmenting-path searches; hash collisions
     * aren't tracked (its verify mode catches a wrong cached cost instead).
     */
    static void attachCacheStats(LeanMurty lm, String label, int n, int k) {
        final long t0 = System.nanoTime();
        lm.statsInterval = statsInterval(k);
        lm.statsListener = (en, pops, frontierCost, worstKeptCost, queueSize, last) ->
            commitCacheStats(label, n, k, t0, pops,
                en.cacheHits, en.cacheMisses, en.prunedChildren, en.infeasibleChildren, en.searches,
                en.tableSize(), en.tableLookups(), en.tableProbes(), 0,
                en.rootCost, frontierCost, worstKeptCost, queueSize, last);
    }

    static void commitCacheStats(String label, int n, int k, long t0, int pops,
                                 long hits, long misses, long pruned, long skipped, long solves,
                                 long tableSize, long lookups, long probes, long hashCollisions,
                                 int rootCost, int frontierCost, int worstKeptCost, int queueSize,
                                 boolean last) {
        CacheStatsEvent ev = new CacheStatsEvent();
        if (!ev.shouldCommit()) return;
        ev.algorithm      = label;
        ev.n              = n;
        ev.k              = k;
        ev.elapsedMs      = (System.nanoTime() - t0) * 1e-6;
        ev.pops           = pops;
        ev.hits           = hits;
        ev.misses         = misses;
        ev.pruned         = pruned;
        ev.skipped        = skipped;
        ev.solves         = solves;
        ev.tableSize      = tableSize;
        ev.lookups        = lookups;
        ev.probes         = probes;
        ev.hashCollisions = hashCollisions;
        ev.rootCost       = rootCost;
        ev.frontierCost   = frontierCost;
        ev.worstKeptCost  = worstKeptCost;
        ev.queueSize      = queueSize;
        ev.finalSample    = last;
        ev.commit();
    }
}
