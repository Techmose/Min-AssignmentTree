import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;

/**
 * LeanMurty -- JavaFastmurty's enumeration (fastmurty split order, warm
 * starts, cost bound) rebuilt around storing as little as possible.
 *
 * 1. Lazy children. A queued child is not a solved state. It is one heap
 *    slot: a long key (cost << 32 | parent record id) plus an int split
 *    index p. Most children are never popped, so they never get a state.
 *    When a child is popped, its state is rebuilt from the parent record by
 *    rerunning its single augmenting-path search (about k extra searches
 *    against roughly m*k for the whole run).
 *
 * 2. Read-only child search. A child differs from its parent by one row
 *    losing its column, so its cost is parentCost + D, where D is the
 *    shortest augmenting path from that row back to its old column.
 *    The search keeps distances in scratch arrays and only touches the
 *    prices and matching when a popped child is rebuilt, so evaluating a
 *    child copies nothing and needs no undo. Excluded columns are skipped
 *    instead of priced at "infinity", so no cost sum can overflow.
 *
 * 3. Primitive queue that shrinks. LeanHeap is MurtyQueue's interval heap
 *    on a long[] key array and an int[] payload array, with no objects.
 *    After t solutions have been output, only k - t queue slots can
 *    matter, so capacity drops by one per pop and the cost bound tightens
 *    sooner.
 *
 * 4. Pooled parent records. A popped node that queues children is written
 *    once to chunked slab arrays: assignment and split order in the
 *    narrowest index type that fits n (byte up to n=256, short up to
 *    65536, int beyond), column prices as int, fixed rows as a bitmap,
 *    and a pointer into a shared, append-only exclusion list. Row prices
 *    are not stored: matched edges are tight, so u[i] = c[i][x[i]] - v[x[i]].
 *    Each record counts the queue entries that point at it and goes back
 *    on a free list when the count reaches zero. All solving happens in
 *    full-width int scratch arrays; only stored records are narrow, so n
 *    is never limited by the storage width.
 *
 * 5. Optional cost-only cache (off by default). With lazy children a cache
 *    hit only needs the subproblem's free-row cost, never a state. Entries
 *    are a 64-bit Zobrist hash, an independent 32-bit check hash and the
 *    cost (16 bytes with the table's slack). Every child is looked up, and
 *    every child that gets solved is inserted, for the whole run. Every
 *    popped child's cost is recomputed during its rebuild, so with verify
 *    on, any wrong cached cost is caught immediately.
 */
public class LeanMurty implements Enumerator {
    final AssignmentProblem problem;
    final int n;
    final int[] cf;               // flat row-major cost matrix

    // working state of the current node, 1-indexed (index 0 unused)
    final int[] u, v, x, y;       // row price, column price, row->column, column->row
    final boolean[] fixedW;       // current node's fixed rows
    final boolean[] exclMark;     // columns forbidden for the row being searched
    final boolean[] freeMark;     // columns free in the current child (cache keys only)

    // search scratch, indexed by 1-based column
    final int[] dist, predRow, scanned, freeCols;
    final boolean[] done;

    // split-order scratch, 0-indexed
    final int[] order, estimate, bestColumn;
    final boolean[] colAvail;

    final LeanRecords rec;
    final LeanIntList exCol = new LeanIntList();   // shared exclusion lists: column (0-indexed)
    final LeanIntList exNext = new LeanIntList();  //                         next node, or -1

    // current node's own exclusions: column nodeExclCol, then the list from nodeExclNext
    int nodeCost, nodeSplitRow, nodeExclCol, nodeExclNext;

    // configuration
    public boolean useCache = false;
    public boolean verify = true;

    // cache keys
    final long[] z1Row, z1Col, z1Re, z1W, z2Row, z2Col, z2Re, z2W;
    final LeanCostCache cache = new LeanCostCache();

    // stats
    public long searches = 0, rebuilds = 0, prunedChildren = 0, infeasibleChildren = 0;
    public long cacheHits = 0, cacheMisses = 0, cacheInserts = 0;
    public long searchTime = 0;
    public int rootCost = 0;

    /**
     * Optional progress hook, called every {@code statsInterval} pops and
     * once more when enumeration ends. BenchmarkJFR uses it to emit
     * CacheStatsEvent; when null the only cost is one null check per pop.
     */
    public interface StatsListener {
        void onStats(LeanMurty e, int pops, int frontierCost,
                     int worstKeptCost, int queueSize, boolean last);
    }
    public StatsListener statsListener = null;
    public int statsInterval = 1024;

    public long tableSize()    { return cache.size; }
    public long tableLookups() { return cache.lookups; }
    public long tableProbes()  { return cache.probes; }

    public LeanMurty(AssignmentProblem problem) {
        this(problem, 0x9E3779B97F4A7C15L);
    }

    public LeanMurty(AssignmentProblem problem, long seed) {
        this.problem = problem;
        this.n = problem.numRows;
        this.cf = new int[n * n];
        for (int i = 0; i < n; i++) System.arraycopy(problem.costMatrix[i], 0, cf, i * n, n);

        u = new int[n + 1]; v = new int[n + 1]; x = new int[n + 1]; y = new int[n + 1];
        fixedW = new boolean[n + 1];
        exclMark = new boolean[n + 1];
        freeMark = new boolean[n + 1];
        dist = new int[n + 1]; predRow = new int[n + 1]; scanned = new int[n + 1]; freeCols = new int[n + 1];
        done = new boolean[n + 1];
        order = new int[n]; estimate = new int[n]; bestColumn = new int[n];
        colAvail = new boolean[n];
        rec = new LeanRecords(n);

        SplittableRandom rng = new SplittableRandom(seed);
        z1Row = rand(rng); z1Col = rand(rng); z1Re = rand(rng); z1W = rand(rng);
        z2Row = rand(rng); z2Col = rand(rng); z2Re = rand(rng); z2W = rand(rng);
    }

    private long[] rand(SplittableRandom rng) {
        long[] a = new long[n];
        for (int i = 0; i < n; i++) a[i] = rng.nextLong();
        return a;
    }

    public List<AssignmentSolution> enumerate(int k) {
        List<AssignmentSolution> topK = new ArrayList<>();
        LeanHeap pq = new LeanHeap(k);

        // root: solved from scratch, already materialized in the working arrays
        FastState rs = new FastHungarian(problem).solveFull();
        for (int i = 1; i <= n; i++) {
            x[i] = rs.rowToColumn[i];
            y[x[i]] = i;
            v[i] = rs.colPrice[i];
        }
        deriveRowPrices();
        Arrays.fill(fixedW, false);
        nodeCost = rs.cost;
        rootCost = rs.cost;
        nodeSplitRow = -1;
        nodeExclCol = -1;
        nodeExclNext = -1;

        while (true) {
            topK.add(new AssignmentSolution(currentAssignment(), nodeCost));
            if (topK.size() == k) break;
            pq.maxSize = k - topK.size();   // only k - t more solutions can matter

            expand(pq);

            // counters now include this pop's children
            if (statsListener != null && topK.size() % statsInterval == 0) {
                statsListener.onStats(this, topK.size(), nodeCost,
                    pq.size == 0 ? -1 : (int) (pq.maxKey() >>> 32), pq.size, false);
            }

            if (pq.size == 0) break;
            pq.popMin();
            materialize(pq.popKey, pq.popPay);
        }
        if (statsListener != null) {
            statsListener.onStats(this, topK.size(), nodeCost,
                pq.size == 0 ? -1 : (int) (pq.maxKey() >>> 32), pq.size, true);
        }
        printStats();
        return topK;
    }

    /** Splits the current node and queues its children. */
    private void expand(LeanHeap pq) {
        int m = splitOrder();
        if (m < 2) return;   // one free row has no alternative column

        int recId = -1;      // this node's record, written when the first child is queued

        int numFree = 0;
        int r0 = order[0];
        int c0 = x[r0 + 1];
        freeCols[numFree++] = c0;
        freeMark[c0] = true;
        int freeParentCost = cf[r0 * n + c0 - 1];
        long h1 = z1Row[r0] ^ z1Col[c0 - 1];
        long h2 = z2Row[r0] ^ z2Col[c0 - 1];

        for (int p = 1; p < m; p++) {
            int row = order[p];
            int r1 = row + 1;
            int col1 = x[r1];
            freeCols[numFree++] = col1;
            freeMark[col1] = true;
            freeParentCost += cf[row * n + col1 - 1];
            h1 ^= z1Row[row] ^ z1Col[col1 - 1];
            h2 ^= z2Row[row] ^ z2Col[col1 - 1];

            // forbidden columns for this row: its current column, plus the
            // node's own exclusions if it is the node's split row
            boolean inherits = row == nodeSplitRow;
            exclMark[col1] = true;
            if (inherits) markList(nodeExclCol, nodeExclNext, true);

            int fixedCost = nodeCost - freeParentCost;
            long k1 = 0L;
            int k2 = 0;
            int childCost = -1;
            if (useCache) {
                k1 = h1 ^ z1Re[row];
                long kk2 = h2 ^ z2Re[row];
                for (int j = 1; j <= n; j++) {
                    if (exclMark[j] && freeMark[j]) {
                        k1 ^= z1W[j - 1];
                        kk2 ^= z2W[j - 1];
                    }
                }
                if (k1 == 0L) k1 = 1L;
                k2 = (int) (kk2 ^ (kk2 >>> 32));
                int hit = cache.find(k1, k2);
                if (hit != LeanCostCache.MISSING) {
                    cacheHits++;
                    childCost = fixedCost + hit;
                } else {
                    cacheMisses++;
                }
            }

            if (childCost < 0) {
                int bound = pq.isFull() ? (int) (pq.maxKey() >>> 32) - nodeCost : Integer.MAX_VALUE;
                long t0 = System.nanoTime();
                int d = search(r1, numFree, bound, false);
                searchTime += System.nanoTime() - t0;
                searches++;
                if (d == PRUNED) {
                    prunedChildren++;
                } else if (d == INFEASIBLE) {
                    infeasibleChildren++;
                } else {
                    childCost = nodeCost + d;
                    if (useCache) {
                        cache.put(k1, k2, childCost - fixedCost);
                        cacheInserts++;
                    }
                }
            }

            exclMark[col1] = false;
            if (inherits) markList(nodeExclCol, nodeExclNext, false);

            if (childCost < 0) continue;
            if (pq.isFull() && childCost >= (int) (pq.maxKey() >>> 32)) continue;

            if (recId < 0) recId = writeRecord(m);   // pinned until this expansion ends
            long key = ((long) childCost << 32) | (recId & 0xFFFFFFFFL);
            rec.refs[recId]++;
            if (!pq.isFull()) {
                pq.insert(key, p);
            } else {
                int evicted = (int) pq.maxKey();
                pq.replaceMax(key, p);
                rec.release(evicted);
            }
        }

        for (int f = 0; f < numFree; f++) freeMark[freeCols[f]] = false;
        if (recId >= 0) rec.release(recId);   // drop the pin
    }

    /** Rebuilds a popped child (record parentId, split index p) into the working arrays. */
    private void materialize(long key, int p) {
        int pid = (int) key;
        int queuedCost = (int) (key >>> 32);
        LeanRecords R = rec;

        for (int r = 0; r < n; r++) {
            int col = R.getAssign(pid, r) + 1;
            x[r + 1] = col;
            y[col] = r + 1;
        }
        R.getPrices(pid, v);
        deriveRowPrices();
        R.getFixed(pid, fixedW);

        int pm = R.m[pid];
        int row = R.getOrder(pid, p);
        int r1 = row + 1;
        for (int q = p + 1; q < pm; q++) fixedW[R.getOrder(pid, q) + 1] = true;
        int numFree = 0;
        for (int q = 0; q <= p; q++) freeCols[numFree++] = x[R.getOrder(pid, q) + 1];

        int oldCol0 = x[r1] - 1;
        boolean inherits = row == R.splitRow[pid];
        int parentHead = R.exclHead[pid];
        exclMark[oldCol0 + 1] = true;
        if (inherits) markListFrom(parentHead, true);

        long t0 = System.nanoTime();
        int d = search(r1, numFree, Integer.MAX_VALUE, true);
        searchTime += System.nanoTime() - t0;
        rebuilds++;

        exclMark[oldCol0 + 1] = false;
        if (inherits) markListFrom(parentHead, false);

        nodeCost = R.cost[pid] + d;
        if (verify && nodeCost != queuedCost) {
            throw new IllegalStateException("rebuilt cost " + nodeCost + " != queued cost " + queuedCost);
        }
        nodeSplitRow = row;
        nodeExclCol = oldCol0;
        nodeExclNext = inherits ? parentHead : -1;
        R.release(pid);
    }

    static final int PRUNED = -1;
    static final int INFEASIBLE = -2;

    /**
     * Shortest augmenting path from 1-based row r1, over freeCols[0..numFree),
     * ending at r1's own current column (treated as unmatched). Columns marked
     * in exclMark are skipped for r1.
     *
     * @param apply false: read-only, only the length is computed.
     *              true: update prices and the matching to the child's optimum.
     * @return path length D (the child's cost increase), PRUNED once the length
     *         reaches bound, or INFEASIBLE if r1 has no allowed column
     */
    private int search(int r1, int numFree, int bound, boolean apply) {
        final int[] cf = this.cf, u = this.u, v = this.v, x = this.x, y = this.y;
        final int[] dist = this.dist, predRow = this.predRow, freeCols = this.freeCols;
        final boolean[] done = this.done;
        int target = x[r1];
        for (int f = 0; f < numFree; f++) {
            int j = freeCols[f];
            dist[j] = Integer.MAX_VALUE;
            done[j] = false;
        }

        int nScanned = 0;
        int curRow = r1;
        int curD = 0;
        int dTotal;
        while (true) {
            int ur = u[curRow];
            int base = (curRow - 1) * n - 1;
            if (curRow == r1) {
                for (int f = 0; f < numFree; f++) {
                    int j = freeCols[f];
                    if (done[j] || exclMark[j]) continue;
                    int nd = curD + cf[base + j] - ur - v[j];
                    if (nd < dist[j]) { dist[j] = nd; predRow[j] = curRow; }
                }
            } else {
                for (int f = 0; f < numFree; f++) {
                    int j = freeCols[f];
                    if (done[j]) continue;
                    int nd = curD + cf[base + j] - ur - v[j];
                    if (nd < dist[j]) { dist[j] = nd; predRow[j] = curRow; }
                }
            }

            int best = Integer.MAX_VALUE;
            int bj = -1;
            for (int f = 0; f < numFree; f++) {
                int j = freeCols[f];
                if (!done[j] && dist[j] < best) { best = dist[j]; bj = j; }
            }
            if (bj < 0) return INFEASIBLE;
            if (best >= bound) return PRUNED;
            if (bj == target) { dTotal = best; break; }
            done[bj] = true;
            scanned[nScanned++] = bj;
            curRow = y[bj];
            curD = best;
        }

        if (apply) {
            // each scanned column was reached at dist[j]; shift its price (and its
            // row's) by the remaining path length so every matched edge stays tight
            for (int s = 0; s < nScanned; s++) {
                int j = scanned[s];
                int delta = dTotal - dist[j];
                v[j] -= delta;
                u[y[j]] += delta;
            }
            u[r1] += dTotal;
            int j = target;
            while (true) {
                int i = predRow[j];
                int prev = x[i];
                x[i] = j;
                y[j] = i;
                if (i == r1) break;
                j = prev;
            }
        }
        return dTotal;
    }

    private void deriveRowPrices() {
        for (int i = 1; i <= n; i++) u[i] = cf[(i - 1) * n + x[i] - 1] - v[x[i]];
    }

    private void markList(int firstCol, int nextId, boolean on) {
        exclMark[firstCol + 1] = on;
        markListFrom(nextId, on);
    }

    private void markListFrom(int id, boolean on) {
        while (id >= 0) {
            exclMark[exCol.a[id] + 1] = on;
            id = exNext.a[id];
        }
    }

    private int[] currentAssignment() {
        int[] a = new int[n];
        for (int r = 0; r < n; r++) a[r] = x[r + 1] - 1;
        return a;
    }

    /** Writes the current node as a parent record (refs = 1, the expansion's pin). */
    private int writeRecord(int m) {
        LeanRecords R = rec;
        int id = R.alloc();
        for (int r = 0; r < n; r++) R.setAssign(id, r, x[r + 1] - 1);
        R.setPrices(id, v);
        for (int q = 0; q < m; q++) R.setOrder(id, q, order[q]);
        R.setFixed(id, fixedW);
        R.m[id] = m;
        R.splitRow[id] = nodeSplitRow;
        R.cost[id] = nodeCost;
        if (nodeExclCol >= 0) {
            R.exclHead[id] = exCol.size;
            exCol.add(nodeExclCol);
            exNext.add(nodeExclNext);
        } else {
            R.exclHead[id] = -1;
        }
        R.refs[id] = 1;
        return id;
    }

    /** fastmurty split order (same as JavaFastmurty.splitOrder) on the working arrays. */
    private int splitOrder() {
        int m2 = 0;
        for (int r = 0; r < n; r++) {
            if (!fixedW[r + 1] && r != nodeSplitRow) order[m2++] = r;
        }
        int m = m2 + (nodeSplitRow >= 0 ? 1 : 0);

        Arrays.fill(colAvail, false);
        for (int idx = 0; idx < m2; idx++) colAvail[x[order[idx] + 1] - 1] = true;
        for (int idx = 0; idx < m2; idx++) computeEstimate(idx);

        for (int pos = m2 - 1; pos >= 0; pos--) {
            int maxIdx = 0;
            for (int idx = 1; idx <= pos; idx++) {
                if (estimate[idx] > estimate[maxIdx]) maxIdx = idx;
            }
            swap(maxIdx, pos);
            int deadCol = x[order[pos] + 1] - 1;
            colAvail[deadCol] = false;
            for (int idx = 0; idx < pos; idx++) {
                if (bestColumn[idx] == deadCol) computeEstimate(idx);
            }
        }
        if (nodeSplitRow >= 0) order[m2] = nodeSplitRow;
        return m;
    }

    private void computeEstimate(int idx) {
        int r = order[idx];
        int own = x[r + 1] - 1;
        int ur = u[r + 1];
        int base = r * n;
        int best = Integer.MAX_VALUE;
        int bestCol = -1;
        for (int j = 0; j < n; j++) {
            if (!colAvail[j] || j == own) continue;
            int reduced = cf[base + j] - ur - v[j + 1];
            if (reduced < best) { best = reduced; bestCol = j; }
        }
        estimate[idx] = best;
        bestColumn[idx] = bestCol;
    }

    private void swap(int a, int b) {
        int t = order[a]; order[a] = order[b]; order[b] = t;
        t = estimate[a]; estimate[a] = estimate[b]; estimate[b] = t;
        t = bestColumn[a]; bestColumn[a] = bestColumn[b]; bestColumn[b] = t;
    }

    public void printStats() {
        System.out.printf("child searches: %d (pruned %d, infeasible %d), rebuilds: %d, search time %.4fs%n",
            searches, prunedChildren, infeasibleChildren, rebuilds, searchTime * 1e-9);
        System.out.printf("parent records: peak %d live, %d bytes each (index width %d bytes)%n",
            rec.peakLive, rec.bytesPerRecord(), rec.width);
        if (useCache) {
            System.out.printf("cache hits: %d, misses: %d, inserts: %d, entries: %d%n",
                cacheHits, cacheMisses, cacheInserts, cache.size);
        }
    }
}

/**
 * Parent records in chunked slab arrays. Index data (assignment, split
 * order) uses the narrowest type that holds 0..n-1; blocks hold a fixed
 * number of records so no single array grows past a few MB, whatever n is.
 */
final class LeanRecords {
    final int n, words, width, shift, mask;
    byte[][] a8, o8;
    short[][] a16, o16;
    int[][] a32, o32;
    int[][] price;
    long[][] fixed;
    int[] m = new int[0], splitRow = new int[0], exclHead = new int[0], cost = new int[0], refs = new int[0];
    int cap = 0, next = 0, live = 0, peakLive = 0;
    int[] freeList = new int[16];
    int freeTop = 0;

    LeanRecords(int n) {
        this.n = n;
        this.words = (n + 63) >>> 6;
        this.width = n <= 256 ? 1 : n <= 65536 ? 2 : 4;
        int perBlock = Integer.highestOneBit(Math.max(1, (1 << 20) / Math.max(1, n)));
        this.shift = Integer.numberOfTrailingZeros(perBlock);
        this.mask = perBlock - 1;
        a8 = new byte[0][]; o8 = new byte[0][];
        a16 = new short[0][]; o16 = new short[0][];
        a32 = new int[0][]; o32 = new int[0][];
        price = new int[0][];
        fixed = new long[0][];
    }

    int bytesPerRecord() {
        return 2 * n * width + 4 * n + 8 * words + 4 * 5;
    }

    int alloc() {
        int id;
        if (freeTop > 0) {
            id = freeList[--freeTop];
        } else {
            id = next++;
            ensure(id);
        }
        if (++live > peakLive) peakLive = live;
        return id;
    }

    void release(int id) {
        if (--refs[id] == 0) {
            if (freeTop == freeList.length) freeList = Arrays.copyOf(freeList, freeTop * 2);
            freeList[freeTop++] = id;
            live--;
        }
    }

    private void ensure(int id) {
        if (id >= cap) {
            int nc = Math.max(cap * 2, mask + 1);
            m = Arrays.copyOf(m, nc);
            splitRow = Arrays.copyOf(splitRow, nc);
            exclHead = Arrays.copyOf(exclHead, nc);
            cost = Arrays.copyOf(cost, nc);
            refs = Arrays.copyOf(refs, nc);
            cap = nc;
        }
        int b = id >>> shift;
        if (b >= price.length) {
            int nb = Math.max(b + 1, price.length * 2);
            price = Arrays.copyOf(price, nb);
            fixed = Arrays.copyOf(fixed, nb);
            if (width == 1) { a8 = Arrays.copyOf(a8, nb); o8 = Arrays.copyOf(o8, nb); }
            else if (width == 2) { a16 = Arrays.copyOf(a16, nb); o16 = Arrays.copyOf(o16, nb); }
            else { a32 = Arrays.copyOf(a32, nb); o32 = Arrays.copyOf(o32, nb); }
        }
        if (price[b] == null) {
            int len = (mask + 1) * n;
            price[b] = new int[len];
            fixed[b] = new long[(mask + 1) * words];
            if (width == 1) { a8[b] = new byte[len]; o8[b] = new byte[len]; }
            else if (width == 2) { a16[b] = new short[len]; o16[b] = new short[len]; }
            else { a32[b] = new int[len]; o32[b] = new int[len]; }
        }
    }

    int getAssign(int id, int i) {
        int b = id >>> shift, o = (id & mask) * n + i;
        if (width == 1) return a8[b][o] & 0xFF;
        if (width == 2) return a16[b][o] & 0xFFFF;
        return a32[b][o];
    }

    void setAssign(int id, int i, int val) {
        int b = id >>> shift, o = (id & mask) * n + i;
        if (width == 1) a8[b][o] = (byte) val;
        else if (width == 2) a16[b][o] = (short) val;
        else a32[b][o] = val;
    }

    int getOrder(int id, int i) {
        int b = id >>> shift, o = (id & mask) * n + i;
        if (width == 1) return o8[b][o] & 0xFF;
        if (width == 2) return o16[b][o] & 0xFFFF;
        return o32[b][o];
    }

    void setOrder(int id, int i, int val) {
        int b = id >>> shift, o = (id & mask) * n + i;
        if (width == 1) o8[b][o] = (byte) val;
        else if (width == 2) o16[b][o] = (short) val;
        else o32[b][o] = val;
    }

    /** Column prices to/from a 1-indexed array. */
    void setPrices(int id, int[] v1) {
        System.arraycopy(v1, 1, price[id >>> shift], (id & mask) * n, n);
    }

    void getPrices(int id, int[] v1) {
        System.arraycopy(price[id >>> shift], (id & mask) * n, v1, 1, n);
    }

    void setFixed(int id, boolean[] fixed1) {
        long[] blk = fixed[id >>> shift];
        int base = (id & mask) * words;
        Arrays.fill(blk, base, base + words, 0L);
        for (int r = 0; r < n; r++) if (fixed1[r + 1]) blk[base + (r >>> 6)] |= 1L << r;
    }

    void getFixed(int id, boolean[] fixed1) {
        long[] blk = fixed[id >>> shift];
        int base = (id & mask) * words;
        for (int r = 0; r < n; r++) fixed1[r + 1] = (blk[base + (r >>> 6)] & (1L << r)) != 0;
    }
}

/** Growable int array. */
final class LeanIntList {
    int[] a = new int[1024];
    int size = 0;

    void add(int val) {
        if (size == a.length) a = Arrays.copyOf(a, size * 2);
        a[size++] = val;
    }
}

/**
 * MurtyQueue's interval heap on primitive arrays: key (cost << 32 | record
 * id) and payload (split index). Capacity is fixed; maxSize may shrink.
 */
final class LeanHeap {
    final long[] key;
    final int[] pay;
    int size = 0;
    int maxSize;
    long popKey;
    int popPay;

    LeanHeap(int capacity) {
        key = new long[capacity];
        pay = new int[capacity];
        maxSize = capacity;
    }

    boolean isFull() { return size >= maxSize; }

    long maxKey() { return size == 1 ? key[0] : key[1]; }

    private void swap(int i, int j) {
        long tk = key[i]; key[i] = key[j]; key[j] = tk;
        int tp = pay[i]; pay[i] = pay[j]; pay[j] = tp;
    }

    void insert(long k, int p) {
        int pos = size++;
        key[pos] = k;
        pay[pos] = p;
        if ((pos & 1) == 0) {
            int childNode = pos / 2;
            if (childNode == 0) return;
            int parentNode = (childNode - 1) / 2;
            int lo = 2 * parentNode, hi = lo + 1;
            if (key[pos] < key[lo]) { swap(pos, lo); siftUpLo(lo); }
            else if (key[pos] > key[hi]) { swap(pos, hi); siftUpHi(hi); }
        } else {
            int lo = pos - 1;
            if (key[pos] < key[lo]) { swap(pos, lo); siftUpLo(lo); }
            siftUpHi(pos);
        }
    }

    private void siftUpLo(int pos) {
        while (true) {
            int childNode = pos / 2;
            if (childNode == 0) return;
            int lo = 2 * ((childNode - 1) / 2);
            if (key[pos] < key[lo]) { swap(pos, lo); pos = lo; } else return;
        }
    }

    private void siftUpHi(int pos) {
        while (true) {
            int childNode = pos / 2;
            if (childNode == 0) return;
            int hi = 2 * ((childNode - 1) / 2) + 1;
            if (key[pos] > key[hi]) { swap(pos, hi); pos = hi; } else return;
        }
    }

    /** Removes the minimum into popKey / popPay. */
    void popMin() {
        popKey = key[0];
        popPay = pay[0];
        int limit = size - 1;
        size = limit;
        if (limit == 0) return;
        long ck = key[limit];
        int cp = pay[limit];
        int pos = 0, child = 2;
        while (child < limit) {
            long cv = key[child];
            int right = child + 2;
            if (right < limit && key[right] < cv) { child = right; cv = key[right]; }
            if (ck < cv) break;
            key[pos] = cv;
            pay[pos] = pay[child];
            right = child + 1;
            if (right < limit && ck > key[right]) {
                long tk = key[right]; int tp = pay[right];
                key[right] = ck; pay[right] = cp;
                ck = tk; cp = tp;
            }
            pos = child;
            child = (pos << 1) + 2;
        }
        key[pos] = ck;
        pay[pos] = cp;
    }

    /** Replaces the maximum; caller guarantees k < maxKey(). */
    void replaceMax(long k, int p) {
        if (size == 1) { key[0] = k; pay[0] = p; return; }
        long ck = k;
        int cp = p;
        int pos = 1, child = 3;
        if (ck < key[0]) {
            long tk = key[0]; int tp = pay[0];
            key[0] = ck; pay[0] = cp;
            ck = tk; cp = tp;
        }
        int sizeLimit = (size - 2) & -4;
        while (child < sizeLimit) {
            long cv = key[child];
            int right = child + 2;
            if (key[right] > cv) { child = right; cv = key[right]; }
            if (ck > cv) break;
            key[pos] = cv;
            pay[pos] = pay[child];
            int lo = child - 1;
            if (ck < key[lo]) {
                long tk = key[lo]; int tp = pay[lo];
                key[lo] = ck; pay[lo] = cp;
                ck = tk; cp = tp;
            }
            pos = child;
            child = (pos << 1) + 1;
        }
        int corner = size - child;
        if (corner >= 0) {
            if (corner == 0) child -= 1;
            else if (corner == 2) {
                int right = child + 1;
                if (key[right] > key[child]) child = right;
            }
            if (ck < key[child]) {
                key[pos] = key[child];
                pay[pos] = pay[child];
                pos = child;
                if ((pos & 1) == 1) {
                    int lo = pos - 1;
                    if (ck < key[lo]) {
                        long tk = key[lo]; int tp = pay[lo];
                        key[lo] = ck; pay[lo] = cp;
                        ck = tk; cp = tp;
                    }
                }
            }
        }
        key[pos] = ck;
        pay[pos] = cp;
    }
}

/** Open-addressing cost cache: 64-bit hash (0 = empty), 32-bit check hash, cost. */
final class LeanCostCache {
    static final int MISSING = Integer.MIN_VALUE;
    long[] h = new long[1 << 12];
    int[] chk = new int[1 << 12];
    int[] val = new int[1 << 12];
    int mask = (1 << 12) - 1;
    int size = 0;
    long lookups = 0, probes = 0;   // stats only

    private static int index(long k, int m) {
        return (int) (k ^ (k >>> 32)) & m;
    }

    int find(long k1, int k2) {
        lookups++;
        int i = index(k1, mask);
        long e;
        while ((e = h[i]) != 0L) {
            probes++;
            if (e == k1 && chk[i] == k2) return val[i];
            i = (i + 1) & mask;
        }
        probes++;
        return MISSING;
    }

    void put(long k1, int k2, int cost) {
        if ((size + 1) * 2 > h.length) grow();
        insert(h, chk, val, mask, k1, k2, cost);
        size++;
    }

    private static void insert(long[] h, int[] chk, int[] val, int m, long k1, int k2, int cost) {
        int i = index(k1, m);
        while (h[i] != 0L) i = (i + 1) & m;
        h[i] = k1;
        chk[i] = k2;
        val[i] = cost;
    }

    private void grow() {
        int nl = h.length << 1;
        long[] nh = new long[nl];
        int[] nc = new int[nl], nv = new int[nl];
        for (int i = 0; i < h.length; i++) {
            if (h[i] != 0L) insert(nh, nc, nv, nl - 1, h[i], chk[i], val[i]);
        }
        h = nh; chk = nc; val = nv; mask = nl - 1;
    }
}
