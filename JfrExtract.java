
import java.io.*;
import java.nio.file.*;
import java.util.*;
import jdk.jfr.consumer.*;

public class JfrExtract {

    static class AlgoWindow {
        final String algorithm;
        final int    n, k;
        final long   startMs, endMs;
        final int    numBuckets;

        AlgoWindow(String algorithm, int n, int k, long startMs, long endMs, int numBuckets) {
            this.algorithm  = algorithm;
            this.n = n; this.k = k;
            this.startMs    = startMs;
            this.endMs      = endMs;
            this.numBuckets = numBuckets;
        }

        boolean contains(long tsMs) {
            return tsMs >= startMs && tsMs <= endMs;
        }

        int bucket(long tsMs) {
            long duration = endMs - startMs;
            if (duration <= 0) return 0;
            int b = (int)((tsMs - startMs) * numBuckets / duration);
            return Math.min(b, numBuckets - 1);
        }
    }

    public static void main(String[] args) throws Exception {

        int NUM_BUCKETS = 10;

        Path jfrDir = Paths.get("JFR");
        if (!Files.isDirectory(jfrDir)) {
            System.err.println("No JFR/ directory found. Run from your project root.");
            System.exit(1);
        }

        List<Path> jfrFiles = new ArrayList<>();
        try (var stream = Files.list(jfrDir)) {
            stream.filter(p -> p.toString().endsWith(".jfr"))
                  .sorted()
                  .forEach(jfrFiles::add);
        }

        if (jfrFiles.isEmpty()) {
            System.err.println("No .jfr files found in JFR/");
            System.exit(1);
        }

        System.out.printf("Found %d JFR file(s)%n", jfrFiles.size());

        try (PrintWriter algCsv   = new PrintWriter(new FileWriter("jfr_algorithms.csv"));
             PrintWriter cpuCsv   = new PrintWriter(new FileWriter("jfr_cpu.csv"));
             PrintWriter stackCsv = new PrintWriter(new FileWriter("jfr_stacks.csv"));
             PrintWriter cacheCsv = new PrintWriter(new FileWriter("jfr_cache_stats.csv"))) {

            algCsv.println("file,algorithm,n,k,duration_ms");
            cpuCsv.println("file,timestamp_ms,machineTotal,jvmUser,jvmSystem");
            stackCsv.println("file,algorithm,n,k,bucket_index,bucket_start_ms,class,method,sample_count,pct_of_bucket");
            cacheCsv.println("file,algorithm,n,k,timestamp_ms,elapsed_ms,pops,hits,misses,pruned,skipped,solves,"
                + "table_size,lookups,probes,hash_collisions,root_cost,frontier_cost,worst_kept_cost,queue_size,final");

            int totalCacheRows = 0;

            for (Path jfrFile : jfrFiles) {
                String fname = jfrFile.getFileName().toString();
                System.out.println("  Processing: " + fname);

                // ── Pass 1: collect AlgorithmEvent windows + CacheStatsEvents ──
                List<AlgoWindow> windows = new ArrayList<>();
                int cacheRows = 0;

                try (RecordingFile rf = new RecordingFile(jfrFile)) {
                    while (rf.hasMoreEvents()) {
                        RecordedEvent event = rf.readEvent();
                        String type = event.getEventType().getName();

                        if (type.equals("AlgorithmEvent") || type.endsWith(".AlgorithmEvent")) {
                            long startMs = event.getStartTime().toEpochMilli();
                            long endMs   = event.getEndTime().toEpochMilli();
                            String algo  = safeString(event, "algorithm");
                            int    n     = safeInt(event, "n");
                            int    k     = safeInt(event, "k");

                            windows.add(new AlgoWindow(algo, n, k, startMs, endMs, NUM_BUCKETS));
                            algCsv.printf("%s,%s,%d,%d,%.3f%n",
                                fname, algo, n, k, (double)(endMs - startMs));

                        } else if (type.equals("CacheStatsEvent") || type.endsWith(".CacheStatsEvent")) {
                            cacheCsv.printf(Locale.ROOT,
                                "%s,%s,%d,%d,%d,%.3f,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%b%n",
                                fname,
                                safeString(event, "algorithm"),
                                safeInt(event, "n"),
                                safeInt(event, "k"),
                                event.getStartTime().toEpochMilli(),
                                safeDouble(event, "elapsedMs"),
                                safeInt(event, "pops"),
                                safeLong(event, "hits"),
                                safeLong(event, "misses"),
                                safeLong(event, "pruned"),
                                safeLong(event, "skipped"),
                                safeLong(event, "solves"),
                                safeLong(event, "tableSize"),
                                safeLong(event, "lookups"),
                                safeLong(event, "probes"),
                                safeLong(event, "hashCollisions"),
                                safeInt(event, "rootCost"),
                                safeInt(event, "frontierCost"),
                                safeInt(event, "worstKeptCost"),
                                safeInt(event, "queueSize"),
                                safeBoolean(event, "finalSample"));
                            cacheRows++;
                        }
                    }
                }

                totalCacheRows += cacheRows;
                System.out.printf("    Found %d algorithm windows, %d cache-stats samples%n",
                    windows.size(), cacheRows);

                if (windows.isEmpty()) {
                    System.out.println("    WARNING: No AlgorithmEvents found — " +
                        "make sure you're using the updated BenchmarkJFR.java with custom events.");
                }

                // ── Pass 2: tag ExecutionSamples to windows + buckets ────────
                Map<AlgoWindow, Map<Integer, Map<String, Integer>>> windowBucketCounts = new LinkedHashMap<>();
                for (AlgoWindow w : windows) {
                    Map<Integer, Map<String, Integer>> buckets = new LinkedHashMap<>();
                    for (int i = 0; i < NUM_BUCKETS; i++)
                        buckets.put(i, new LinkedHashMap<>());
                    windowBucketCounts.put(w, buckets);
                }

                int totalSamples = 0, taggedSamples = 0;

                try (RecordingFile rf = new RecordingFile(jfrFile)) {
                    while (rf.hasMoreEvents()) {
                        RecordedEvent event = rf.readEvent();
                        String type = event.getEventType().getName();

                        if (type.equals("jdk.CPULoad")) {
                            cpuCsv.printf("%s,%d,%.4f,%.4f,%.4f%n",
                                fname,
                                event.getStartTime().toEpochMilli(),
                                safeFloat(event, "machineTotal"),
                                safeFloat(event, "jvmUser"),
                                safeFloat(event, "jvmSystem"));
                            continue;
                        }

                        if (!type.equals("jdk.ExecutionSample")) continue;
                        totalSamples++;

                        long tsMs = event.getStartTime().toEpochMilli();

                        AlgoWindow matched = null;
                        for (AlgoWindow w : windows) {
                            if (w.contains(tsMs)) { matched = w; break; }
                        }
                        if (matched == null) continue;
                        taggedSamples++;

                        RecordedStackTrace stack = event.getStackTrace();
                        if (stack == null || stack.getFrames().isEmpty()) continue;

                        RecordedFrame topFrame = stack.getFrames().get(0);
                        RecordedMethod m = topFrame.getMethod();
                        if (m == null || m.getType() == null) continue;

                        String key = m.getType().getName() + "\t" + m.getName();
                        int bucket = matched.bucket(tsMs);

                        windowBucketCounts.get(matched).get(bucket).merge(key, 1, Integer::sum);
                    }
                }

                System.out.printf("    ExecutionSamples: %d total, %d tagged%n",
                    totalSamples, taggedSamples);

                // ── Write bucketed stack rows ────────────────────────────────
                for (AlgoWindow w : windows) {
                    Map<Integer, Map<String, Integer>> buckets = windowBucketCounts.get(w);
                    long bucketDurationMs = (w.endMs - w.startMs) / NUM_BUCKETS;

                    for (int i = 0; i < NUM_BUCKETS; i++) {
                        Map<String, Integer> counts = buckets.get(i);
                        int total = counts.values().stream().mapToInt(Integer::intValue).sum();

                        final int    bucketIdx   = i;
                        final long   bucketStart = w.startMs + (i * bucketDurationMs);

                        if (total == 0) {
                            System.out.printf("    WARNING: 0 samples in bucket %d for %s n=%d k=%d%n",
                                bucketIdx, w.algorithm, w.n, w.k);
                            continue;
                        }

                        counts.entrySet().stream()
                            .sorted((a, b) -> b.getValue() - a.getValue())
                            .forEach(entry -> {
                                String[] parts = entry.getKey().split("\t", 2);
                                double pct = 100.0 * entry.getValue() / total;
                                stackCsv.printf("%s,%s,%d,%d,%d,%d,%s,%s,%d,%.2f%n",
                                    fname, w.algorithm, w.n, w.k,
                                    bucketIdx, bucketStart,
                                    parts[0], parts[1],
                                    entry.getValue(), pct);
                            });
                    }
                }
            }

            if (totalCacheRows == 0) {
                System.out.println("  NOTE: no CacheStatsEvents found — jfr_cache_stats.csv has only a header. "
                    + "Recordings made before CacheStatsEvent was added won't have them.");
            }
        }

        System.out.println("Written: jfr_algorithms.csv");
        System.out.println("Written: jfr_cpu.csv");
        System.out.println("Written: jfr_stacks.csv");
        System.out.println("Written: jfr_cache_stats.csv");
    }

    static String safeString(RecordedEvent e, String f) {
        try { return e.getString(f); } catch (Exception ex) { return ""; }
    }
    static int safeInt(RecordedEvent e, String f) {
        try { return e.getInt(f); } catch (Exception ex) { return -1; }
    }
    static long safeLong(RecordedEvent e, String f) {
        try { return e.getLong(f); } catch (Exception ex) { return -1L; }
    }
    static double safeDouble(RecordedEvent e, String f) {
        try { return e.getDouble(f); } catch (Exception ex) { return -1.0; }
    }
    static boolean safeBoolean(RecordedEvent e, String f) {
        try { return e.getBoolean(f); } catch (Exception ex) { return false; }
    }
    static float safeFloat(RecordedEvent e, String f) {
        try { return e.getFloat(f); } catch (Exception ex) { return 0f; }
    }
}
