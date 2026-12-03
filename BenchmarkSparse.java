import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * Sparse vs dense benchmark for the subproblem cache.
 *
 * "Density" = fraction of cells a row is allowed to use. Forbidden cells get
 * cost BIG = n * COST_RANGE + 1, so any assignment that uses one is worse than
 * every assignment that uses only allowed cells: the enumerators list all
 * allowed-only solutions first. A hidden random permutation is always allowed,
 * so every matrix has at least one allowed-only solution.
 *
 * For each (n, density, seed), runs JavaFastmurty (no cache, the reference)
 * and FastCacheEnumerator on the same matrix, checks that both return the same
 * costs, and writes one row to sparse_results.csv with the cache hit rate,
 * timings and solve counts. Plot with plot_sparse.py.
 *
 * COST_RANGE is 10,000 (not BenchmarkJFR's 999,999) because AssignmentProblem
 * stores its "infinity" (sum of all cells + 1) in an int; with mostly-BIG
 * matrices a larger range overflows. Dense runs use the same range so every
 * density is compared on equal terms.
 */
public class BenchmarkSparse {

    // =========================================================================
    // CONFIGURE
    // =========================================================================
    static final int[]    N_VALUES   = { 20, 30, 40 };
    static final double[] DENSITIES  = { 1.0, 0.5, 0.25, 0.10 };
    static final int      K          = 100000;
    static final long[]   SEEDS      = { 42L, 43L, 44L };   // several matrices per point, averaged in the plot
    static final int      COST_RANGE = 10000;               // allowed cells drawn from [0, COST_RANGE)
    static final String   OUTPUT     = "sparse_results.csv";

    public static void main(String[] args) throws IOException {
        System.out.printf("n=%s  density=%s  k=%d  seeds=%d  costRange=%d%n",
            java.util.Arrays.toString(N_VALUES), java.util.Arrays.toString(DENSITIES),
            K, SEEDS.length, COST_RANGE);

        try (PrintWriter csv = new PrintWriter(new FileWriter(OUTPUT))) {
            csv.println("n,density,seed,k,allowed_pct,fastmurty_ms,fastcache_ms,speedup,"
                + "hits,misses,hit_rate_pct,pruned,solves,fastmurty_solves,table_size,"
                + "probes_per_lookup,allowed_only_in_topk,costs_match");

            for (int n : N_VALUES) {
                for (double density : DENSITIES) {
                    for (long seed : SEEDS) {
                        runOne(csv, n, density, seed);
                        csv.flush();
                    }
                }
            }
        }
        System.out.println("Written: " + OUTPUT);
    }

    static void runOne(PrintWriter csv, int n, double density, long seed) {
        int[][] matrix = sparseMatrix(n, density, seed);
        int big = bigCost(n);

        long sum = 0;
        int allowed = 0;
        for (int[] row : matrix)
            for (int v : row) { sum += v; if (v < big) allowed++; }
        if (sum + 1 > Integer.MAX_VALUE) {
            System.out.printf("SKIP n=%d density=%.2f: cell sum %d overflows AssignmentProblem.infinity%n",
                n, density, sum);
            return;
        }
        AssignmentProblem problem = new AssignmentProblem(matrix);

        // reference: no cache
        System.gc();
        JavaFastmurty ref = new JavaFastmurty(problem);
        long t0 = System.nanoTime();
        List<AssignmentSolution> refSols = ref.enumerate(K);
        long refNs = System.nanoTime() - t0;

        // cache
        System.gc();
        FastCacheEnumerator fc = new FastCacheEnumerator(problem);
        t0 = System.nanoTime();
        List<AssignmentSolution> fcSols = fc.enumerate(K);
        long fcNs = System.nanoTime() - t0;

        boolean match = refSols.size() == fcSols.size();
        for (int i = 0; match && i < refSols.size(); i++)
            match = refSols.get(i).cost == fcSols.get(i).cost;

        int allowedOnly = 0;
        for (AssignmentSolution s : fcSols) if (s.cost < big) allowedOnly++;

        long lookups = (long) fc.cacheHits + fc.cacheMisses;
        double hitRate = lookups == 0 ? 0 : 100.0 * fc.cacheHits / lookups;
        double probesPerLookup = fc.tableLookups() == 0 ? 0 : (double) fc.tableProbes() / fc.tableLookups();

        csv.printf(Locale.ROOT, "%d,%.2f,%d,%d,%.1f,%.3f,%.3f,%.3f,%d,%d,%.2f,%d,%d,%d,%d,%.3f,%d,%b%n",
            n, density, seed, K, 100.0 * allowed / (n * n),
            refNs * 1e-6, fcNs * 1e-6, (double) refNs / fcNs,
            fc.cacheHits, fc.cacheMisses, hitRate, fc.prunedChildren, fc.totalCalls, ref.totalCalls,
            fc.tableSize(), probesPerLookup, allowedOnly, match);

        System.out.printf(Locale.ROOT,
            "n=%2d density=%.2f seed=%d | hit %5.1f%% | fastmurty %7.1f ms  fastcache %7.1f ms  (%.2fx) | "
            + "solves %d vs %d | allowed-only %d/%d%s%n",
            n, density, seed, hitRate, refNs * 1e-6, fcNs * 1e-6, (double) refNs / fcNs,
            fc.totalCalls, ref.totalCalls, allowedOnly, fcSols.size(),
            match ? "" : "   *** COSTS DIFFER ***");
    }

    /** Cost of a forbidden cell: more than any allowed-only assignment can cost. */
    static int bigCost(int n) {
        return n * COST_RANGE + 1;
    }

    /**
     * Each cell is allowed with probability {@code density}; a random
     * permutation is always allowed so a fully allowed assignment exists.
     */
    static int[][] sparseMatrix(int n, double density, long seed) {
        Random rng = new Random(seed * 1_000_003L + n);
        int big = bigCost(n);

        int[] perm = new int[n];
        for (int i = 0; i < n; i++) perm[i] = i;
        for (int i = n - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }

        int[][] m = new int[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                boolean allowedCell = j == perm[i] || rng.nextDouble() < density;
                int cost = rng.nextInt(COST_RANGE);   // drawn either way, so dense and sparse share costs
                m[i][j] = allowedCell ? cost : big;
            }
        }
        return m;
    }
}
