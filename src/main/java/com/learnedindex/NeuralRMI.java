package com.learnedindex;

import java.util.Random;

public final class NeuralRMI implements Index {

    public static final int DEFAULT_STAGE2_MODELS = 10_000;
    public static final int DEFAULT_HIDDEN_SIZE = 16;
    public static final int DEFAULT_TRAIN_EPOCHS = 100;
    public static final int DEFAULT_BATCH_SIZE = 128;
    public static final double DEFAULT_LEARNING_RATE = 0.05;
    public static final int DEFAULT_TRAIN_SAMPLES = 50_000;

    private final int numStage2;
    private final int hiddenSize;
    private final int trainEpochs;
    private final int batchSize;
    private final double learningRate;
    private final int trainSamples;
    private final long seed;

    private TwoLayerNeuralNet stage1;
    private LinearRegression[] stage2;
    private int[] minError;
    private int[] maxError;
    private long[] keys;

    public NeuralRMI() {
        this(DEFAULT_STAGE2_MODELS, DEFAULT_HIDDEN_SIZE,
                DEFAULT_TRAIN_EPOCHS, DEFAULT_BATCH_SIZE,
                DEFAULT_LEARNING_RATE, DEFAULT_TRAIN_SAMPLES,
                0xBEEFL);
    }

    public NeuralRMI(int numStage2, int hiddenSize) {
        this(numStage2, hiddenSize,
                DEFAULT_TRAIN_EPOCHS, DEFAULT_BATCH_SIZE,
                DEFAULT_LEARNING_RATE, DEFAULT_TRAIN_SAMPLES,
                0xBEEFL);
    }

    public NeuralRMI(
            int numStage2,
            int hiddenSize,
            int trainEpochs,
            int batchSize,
            double learningRate,
            int trainSamples,
            long seed) {
        if (numStage2 < 1) {
            throw new IllegalArgumentException("numStage2 must be >= 1");
        }
        if (hiddenSize < 1) {
            throw new IllegalArgumentException("hiddenSize must be >= 1");
        }
        this.numStage2 = numStage2;
        this.hiddenSize = hiddenSize;
        this.trainEpochs = trainEpochs;
        this.batchSize = batchSize;
        this.learningRate = learningRate;
        this.trainSamples = trainSamples;
        this.seed = seed;
    }

    @Override
    public void build(long[] sortedKeys) {
        if (sortedKeys == null || sortedKeys.length == 0) {
            throw new IllegalArgumentException("sortedKeys must be non-empty");
        }
        for (int i = 1; i < sortedKeys.length; i++) {
            if (sortedKeys[i] < sortedKeys[i - 1]) {
                throw new IllegalArgumentException(
                        "sortedKeys must be ascending; failed at i=" + i);
            }
        }
        this.keys = sortedKeys;
        final int n = sortedKeys.length;

        int sampleCount = Math.min(trainSamples, n);
        long[] xsTrain = new long[sampleCount];
        int[] ysTrain = new int[sampleCount];
        if (sampleCount == n) {
            for (int i = 0; i < n; i++) {
                xsTrain[i] = sortedKeys[i];
                ysTrain[i] = i;
            }
        } else {
            double step = (double) n / sampleCount;
            Random rng = new Random(seed ^ 0x123L);
            for (int i = 0; i < sampleCount; i++) {
                int base = (int) (i * step);
                int jitter = rng.nextInt(Math.max(1, (int) step));
                int idx = Math.min(n - 1, base + jitter);
                xsTrain[i] = sortedKeys[idx];
                ysTrain[i] = idx;
            }
        }

        this.stage1 = new TwoLayerNeuralNet(hiddenSize, seed);
        stage1.train(xsTrain, ysTrain, trainEpochs, batchSize, learningRate, seed ^ 0x456L);

        int[] routedTo = new int[n];
        int[] bucketCount = new int[numStage2];
        for (int i = 0; i < n; i++) {
            int m = routerFor(sortedKeys[i], n);
            routedTo[i] = m;
            bucketCount[m]++;
        }

        long[][] bucketKeys = new long[numStage2][];
        int[][] bucketPositions = new int[numStage2][];
        for (int m = 0; m < numStage2; m++) {
            bucketKeys[m] = new long[bucketCount[m]];
            bucketPositions[m] = new int[bucketCount[m]];
        }
        int[] writeIdx = new int[numStage2];
        for (int i = 0; i < n; i++) {
            int m = routedTo[i];
            int w = writeIdx[m]++;
            bucketKeys[m][w] = sortedKeys[i];
            bucketPositions[m][w] = i;
        }

        this.stage2 = new LinearRegression[numStage2];
        this.minError = new int[numStage2];
        this.maxError = new int[numStage2];

        for (int m = 0; m < numStage2; m++) {
            long[] xs = bucketKeys[m];
            int[] ys = bucketPositions[m];

            if (xs.length == 0) {
                stage2[m] = LinearRegression.fitSlice(new long[0], 0, 0);
                minError[m] = 0;
                maxError[m] = n - 1;
                continue;
            }

            stage2[m] = LinearRegression.fit(xs, ys);

            int lo = Integer.MAX_VALUE;
            int hi = Integer.MIN_VALUE;
            for (int i = 0; i < xs.length; i++) {
                double predicted = stage2[m].predict(xs[i]);
                long errLong = Math.round((double) ys[i] - predicted);
                if (errLong > Integer.MAX_VALUE - 1) errLong = Integer.MAX_VALUE - 1;
                if (errLong < Integer.MIN_VALUE + 1) errLong = Integer.MIN_VALUE + 1;
                int err = (int) errLong;
                if (err < lo) lo = err;
                if (err > hi) hi = err;
            }
            minError[m] = lo - 1;
            maxError[m] = hi + 1;
        }
    }

    private int routerFor(long key, int n) {
        double pred = stage1.predict(key);
        if (pred < 0) pred = 0;
        if (pred > n - 1) pred = n - 1;

        int m = (int) Math.floor(pred * numStage2 / (double) n);
        if (m < 0) m = 0;
        if (m >= numStage2) m = numStage2 - 1;
        return m;
    }

    @Override
    public int lookup(long key) {
        final int n = keys.length;

        int m = routerFor(key, n);

        double predD = stage2[m].predict(key);
        if (predD < 0.0) predD = 0.0;
        else if (predD > n - 1) predD = n - 1;
        int pred = (int) Math.round(predD);

        long lowL = (long) pred + (long) minError[m];
        long highL = (long) pred + (long) maxError[m];
        if (lowL < 0) lowL = 0;
        if (highL > n - 1) highL = n - 1;
        int low = (int) lowL;
        int high = (int) highL;
        if (low > high) {
            low = 0;
            high = n - 1;
        }

        return binarySearch(keys, low, high, key);
    }

    private static int binarySearch(long[] arr, int low, int high, long key) {
        while (low <= high) {
            int mid = (low + high) >>> 1;
            long midVal = arr[mid];
            if (midVal < key) {
                low = mid + 1;
            } else if (midVal > key) {
                high = mid - 1;
            } else {
                return mid;
            }
        }
        return -1;
    }

    @Override
    public String name() {
        return String.format("NeuralRMI(stage2=%d,h=%d)", numStage2, hiddenSize);
    }

    @Override
    public long estimatedMemoryBytes() {
        long stage1Bytes = stage1 == null ? 0 : stage1.estimatedMemoryBytes();
        long stage2Bytes = (long) numStage2 * (48 + 8 + 4 + 4);
        long arrayHeaders = 4L * 32L;
        return stage1Bytes + stage2Bytes + arrayHeaders;
    }

    public ErrorStats errorStats() {
        long sumWindow = 0;
        int maxWindow = 0;
        long nonEmpty = 0;
        for (int m = 0; m < numStage2; m++) {
            if (stage2[m].sampleCount() == 0) continue;
            int w = maxError[m] - minError[m] + 1;
            sumWindow += w;
            if (w > maxWindow) maxWindow = w;
            nonEmpty++;
        }
        double avg = nonEmpty == 0 ? 0.0 : (double) sumWindow / nonEmpty;
        return new ErrorStats(nonEmpty, avg, maxWindow);
    }

    public static final class ErrorStats {
        public final long nonEmptyBuckets;
        public final double averageWindowSize;
        public final int maxWindowSize;

        ErrorStats(long nonEmptyBuckets, double avg, int max) {
            this.nonEmptyBuckets = nonEmptyBuckets;
            this.averageWindowSize = avg;
            this.maxWindowSize = max;
        }

        @Override
        public String toString() {
            return String.format(
                    "ErrorStats{buckets=%d, avgWindow=%.1f, maxWindow=%d}",
                    nonEmptyBuckets, averageWindowSize, maxWindowSize);
        }
    }
}
