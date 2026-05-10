package com.learnedindex;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;

public final class Benchmark {

    private static final int DEFAULT_NUM_KEYS = 5_000_000;
    private static final int NUM_QUERIES = 2_000_000;
    private static final int WARMUP_LOOKUPS = 1_000_000;
    private static final int RMI_STAGE2_MODELS = 10_000;
    private static final int BTREE_ORDER = 256;
    private static final int NEURAL_HIDDEN_SIZE = 16;
    private static final long RNG_SEED = 0xC0FFEEL;

    public static void main(String[] args) {
        int numKeys = parseN(args, DEFAULT_NUM_KEYS);

        System.out.println();
        System.out.println("============================================================");
        System.out.println(" LearnedIndex benchmark");
        System.out.println("   keys per dataset:    " + numKeys);
        System.out.println("   queries per measure: " + NUM_QUERIES);
        System.out.println("   warmup lookups:      " + WARMUP_LOOKUPS);
        System.out.println("   RMI stage-2 models:  " + RMI_STAGE2_MODELS);
        System.out.println("   NN hidden size:      " + NEURAL_HIDDEN_SIZE);
        System.out.println("   B+tree order:        " + BTREE_ORDER);
        System.out.println("============================================================");
        System.out.println();

        List<Dataset> datasets = new ArrayList<>();
        datasets.add(new Dataset(
                "sequential",
                () -> DataGenerator.sequential(numKeys, 1_000_000L)));
        datasets.add(new Dataset(
                "uniform",
                () -> DataGenerator.uniform(numKeys, 0L, 1_000_000_000_000L, RNG_SEED)));
        datasets.add(new Dataset(
                "lognormal",
                () -> DataGenerator.lognormal(numKeys, 14.0, 2.0, RNG_SEED)));

        for (Dataset ds : datasets) {
            runDataset(ds);
        }

        System.out.println();
    }

    private static void runDataset(Dataset dataset) {
        long[] keys = dataset.generator.get();
        int n = keys.length;

        long[] queries = DataGenerator.sampleQueries(keys, NUM_QUERIES, RNG_SEED + 1);

        System.out.println("------------------------------------------------------------");
        System.out.printf(" Dataset: %-12s   actual key count: %d%n",
                dataset.name, n);
        System.out.println("------------------------------------------------------------");
        System.out.printf(
                " %-30s | %12s | %14s | %12s%n",
                "Index", "Build (ms)", "Lookup (ns)", "Memory (KB)");
        System.out.println(
                "----------------------------------------------------"
                        + "----------------------------------");

        List<Supplier<Index>> indexFactories = new ArrayList<>();
        indexFactories.add(SortedArrayIndex::new);
        indexFactories.add(() -> new BPlusTree(BTREE_ORDER));
        indexFactories.add(TreeMapIndex::new);
        indexFactories.add(() -> new RecursiveModelIndex(RMI_STAGE2_MODELS));
        indexFactories.add(() -> new NeuralRMI(RMI_STAGE2_MODELS, NEURAL_HIDDEN_SIZE));

        int[] reference = null;

        for (Supplier<Index> factory : indexFactories) {
            Index index = factory.get();

            long buildStart = System.nanoTime();
            index.build(keys);
            long buildEndNanos = System.nanoTime() - buildStart;
            double buildMs = buildEndNanos / 1_000_000.0;

            int[] answers = new int[NUM_QUERIES];
            for (int i = 0; i < NUM_QUERIES; i++) {
                answers[i] = index.lookup(queries[i]);
            }
            if (reference == null) {
                reference = answers;
            } else {
                int mismatches = 0;
                for (int i = 0; i < NUM_QUERIES; i++) {
                    if (answers[i] != reference[i]) {
                        if (mismatches < 5) {
                            System.err.printf(
                                    "  !! mismatch in %s at query[%d]=%d : got %d, expected %d%n",
                                    index.name(), i, queries[i], answers[i], reference[i]);
                        }
                        mismatches++;
                    }
                }
                if (mismatches > 0) {
                    System.err.printf(
                            "  !! %s had %d total mismatches — TIMING BELOW IS UNRELIABLE%n",
                            index.name(), mismatches);
                }
            }

            long sink = 0;
            for (int i = 0; i < WARMUP_LOOKUPS; i++) {
                sink ^= index.lookup(queries[i % NUM_QUERIES]);
            }

            long lookupStart = System.nanoTime();
            for (int i = 0; i < NUM_QUERIES; i++) {
                sink ^= index.lookup(queries[i]);
            }
            long lookupNanos = System.nanoTime() - lookupStart;
            double nanosPerLookup = (double) lookupNanos / NUM_QUERIES;

            blackhole(sink);

            long memBytes = index.estimatedMemoryBytes();
            double memKB = memBytes / 1024.0;

            System.out.printf(
                    " %-30s | %12.2f | %14.2f | %12.1f%n",
                    index.name(), buildMs, nanosPerLookup, memKB);
        }

        RecursiveModelIndex tmpLin = new RecursiveModelIndex(RMI_STAGE2_MODELS);
        tmpLin.build(keys);
        RecursiveModelIndex.ErrorStats linStats = tmpLin.errorStats();

        NeuralRMI tmpNN = new NeuralRMI(RMI_STAGE2_MODELS, NEURAL_HIDDEN_SIZE);
        tmpNN.build(keys);
        NeuralRMI.ErrorStats nnStats = tmpNN.errorStats();

        System.out.println();
        System.out.printf("   RMI(linear) bound stats: %s%n", linStats);
        System.out.printf("   NeuralRMI   bound stats: %s%n", nnStats);
        System.out.println();
    }

    private static int parseN(String[] args, int defaultValue) {
        for (int i = 0; i + 1 < args.length; i++) {
            if ("--n".equals(args[i])) {
                try {
                    return Integer.parseInt(args[i + 1]);
                } catch (NumberFormatException nfe) {
                    System.err.println(
                            "Bad --n value '" + args[i + 1] + "', using default " + defaultValue);
                    return defaultValue;
                }
            }
        }
        return defaultValue;
    }

    @SuppressWarnings("unused")
    private static void blackhole(long value) {
        if (value == 0xDEAD_BEEFL && System.nanoTime() == 0L) {
            System.out.println(value);
        }
    }

    private static final class Dataset {
        final String name;
        final Supplier<long[]> generator;

        Dataset(String name, Supplier<long[]> generator) {
            this.name = name;
            this.generator = generator;
        }
    }
}
