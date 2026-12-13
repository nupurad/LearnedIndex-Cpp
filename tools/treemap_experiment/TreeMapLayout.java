// =============================================================================
// TreeMapLayout.java — the Java side of the "std::map vs java.util.TreeMap"
// investigation (see README, Phase 3). This is a measurement harness, not
// part of the C++ library.
//
// It builds a TreeMap<Long, Integer> over the same keys li_bench uses
// (sequential, or uniform via java.util.Random with seed 0xC0FFEE), then times
// 2M random hit lookups (best of 3 passes after a 1M-lookup warm-up), exactly
// like li_bench. Run it under different garbage collectors to test whether
// GC object relocation explains TreeMap's speed:
//
//   java -Xms2g -Xmx2g TreeMapLayout.java uniform 1000000            # G1
//   java -XX:+UnlockExperimentalVMOptions -XX:+UseEpsilonGC \
//        -Xms3g -Xmx3g TreeMapLayout.java uniform 1000000            # never moves
//   java -XX:+UseParallelGC -Xms2g -Xmx2g TreeMapLayout.java uniform 1000000
//
// Pin it to the same core as li_bench (taskset -c N) for a fair comparison.
// Usage: java TreeMapLayout.java <sequential|uniform> <n> [gcBeforeLookups 0|1]
// =============================================================================
import java.util.Arrays;
import java.util.Random;
import java.util.TreeMap;

public class TreeMapLayout {
  public static void main(String[] args) {
    // Step 1: arguments.
    final String dataset = args[0];
    final int n = Integer.parseInt(args[1]);
    final boolean gcBeforeLookups = args.length > 2 && args[2].equals("1");
    final long seed = 0xC0FFEEL;

    // Step 2: the keys, generated exactly like the C++ DataGenerator.
    long[] keys;
    if (dataset.equals("sequential")) {
      keys = new long[n];
      for (int i = 0; i < n; i++) keys[i] = 1_000_000L + i;
    } else {
      Random rng = new Random(seed);
      long range = 1_000_000_000_000L;
      long[] raw = new long[n];
      for (int i = 0; i < n; i++) raw[i] = Math.floorMod(rng.nextLong(), range);
      Arrays.sort(raw);
      int w = 0;  // de-duplicate in place
      for (int i = 0; i < n; i++) if (w == 0 || raw[i] != raw[w - 1]) raw[w++] = raw[i];
      keys = Arrays.copyOf(raw, w);
    }

    // Step 3: build the TreeMap in key order (the same order li_bench uses).
    TreeMap<Long, Integer> tree = new TreeMap<>();
    for (int i = 0; i < keys.length; i++) tree.put(keys[i], i);
    if (gcBeforeLookups) System.gc();  // optionally force a full collection

    // Step 4: the query stream (same seed as li_bench: seed + 1).
    Random qrng = new Random(seed + 1);
    final int queries = 2_000_000;
    long[] q = new long[queries];
    for (int i = 0; i < queries; i++) q[i] = keys[qrng.nextInt(keys.length)];

    // Step 5: warm-up (JIT compilation, caches), then 3 timed passes.
    long sink = 0;
    for (int i = 0; i < 1_000_000; i++) {
      Integer v = tree.get(q[i % queries]);
      sink ^= (v == null ? -1 : v);
    }
    double best = Double.MAX_VALUE;
    for (int rep = 0; rep < 3; rep++) {
      long start = System.nanoTime();
      for (int i = 0; i < queries; i++) {
        Integer v = tree.get(q[i]);
        sink ^= (v == null ? -1 : v);
      }
      best = Math.min(best, (System.nanoTime() - start) / (double) queries);
    }

    // Step 6: report (printing sink keeps the JIT from removing the loop).
    System.out.printf("%s n=%d gcBeforeLookups=%b : %.1f ns/lookup (sink %d)%n",
        dataset, keys.length, gcBeforeLookups, best, sink & 1);
  }
}
