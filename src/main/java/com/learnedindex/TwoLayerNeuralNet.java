package com.learnedindex;

import java.util.Random;

public final class TwoLayerNeuralNet {

    private final int hiddenSize;
    private final double[] w1;
    private final double[] b1;
    private final double[] w2;
    private double b2;

    private double inputMin;
    private double inputScale;
    private double outputScale;

    public TwoLayerNeuralNet(int hiddenSize, long seed) {
        if (hiddenSize < 1) {
            throw new IllegalArgumentException("hiddenSize must be >= 1");
        }
        this.hiddenSize = hiddenSize;
        this.w1 = new double[hiddenSize];
        this.b1 = new double[hiddenSize];
        this.w2 = new double[hiddenSize];
        this.b2 = 0.0;

        Random rng = new Random(seed);
        double heStd = Math.sqrt(2.0);
        for (int j = 0; j < hiddenSize; j++) {
            w1[j] = rng.nextGaussian() * heStd;
            b1[j] = 0.0;
            w2[j] = rng.nextGaussian() * Math.sqrt(2.0 / hiddenSize);
        }
    }

    public void train(
            long[] xs,
            int[] ys,
            int epochs,
            int batchSize,
            double learningRate,
            long seed) {

        if (xs.length != ys.length) {
            throw new IllegalArgumentException("xs and ys length mismatch");
        }
        final int n = xs.length;

        long minKey = Long.MAX_VALUE;
        long maxKey = Long.MIN_VALUE;
        int minPos = Integer.MAX_VALUE;
        int maxPos = Integer.MIN_VALUE;
        for (int i = 0; i < n; i++) {
            if (xs[i] < minKey) minKey = xs[i];
            if (xs[i] > maxKey) maxKey = xs[i];
            if (ys[i] < minPos) minPos = ys[i];
            if (ys[i] > maxPos) maxPos = ys[i];
        }
        this.inputMin = (double) minKey;
        double inputRange = (double) (maxKey - minKey);
        this.inputScale = inputRange == 0.0 ? 1.0 : 1.0 / inputRange;
        double outputRange = (double) (maxPos - minPos);
        this.outputScale = outputRange == 0.0 ? 1.0 : outputRange;

        double[] xNorm = new double[n];
        double[] yNorm = new double[n];
        for (int i = 0; i < n; i++) {
            xNorm[i] = ((double) xs[i] - inputMin) * inputScale;
            yNorm[i] = (double) (ys[i] - minPos) / outputScale;
        }

        int[] perm = new int[n];
        for (int i = 0; i < n; i++) perm[i] = i;
        Random rng = new Random(seed);

        double[] z1 = new double[hiddenSize];
        double[] a1 = new double[hiddenSize];
        double[] dW1 = new double[hiddenSize];
        double[] db1 = new double[hiddenSize];
        double[] dW2 = new double[hiddenSize];

        for (int epoch = 0; epoch < epochs; epoch++) {
            for (int i = n - 1; i > 0; i--) {
                int swapIdx = rng.nextInt(i + 1);
                int tmp = perm[i];
                perm[i] = perm[swapIdx];
                perm[swapIdx] = tmp;
            }

            for (int batchStart = 0; batchStart < n; batchStart += batchSize) {
                int batchEnd = Math.min(batchStart + batchSize, n);
                int actualBatch = batchEnd - batchStart;

                for (int j = 0; j < hiddenSize; j++) {
                    dW1[j] = 0.0;
                    db1[j] = 0.0;
                    dW2[j] = 0.0;
                }
                double db2 = 0.0;

                for (int s = batchStart; s < batchEnd; s++) {
                    int idx = perm[s];
                    double x = xNorm[idx];
                    double target = yNorm[idx];

                    double yOut = b2;
                    for (int j = 0; j < hiddenSize; j++) {
                        z1[j] = w1[j] * x + b1[j];
                        a1[j] = z1[j] > 0.0 ? z1[j] : 0.0;
                        yOut += w2[j] * a1[j];
                    }

                    double dY = (yOut - target);

                    db2 += dY;
                    for (int j = 0; j < hiddenSize; j++) {
                        dW2[j] += dY * a1[j];
                        double dA1 = dY * w2[j];
                        double dZ1 = z1[j] > 0.0 ? dA1 : 0.0;
                        dW1[j] += dZ1 * x;
                        db1[j] += dZ1;
                    }
                }

                double scale = learningRate / actualBatch;
                for (int j = 0; j < hiddenSize; j++) {
                    w1[j] -= scale * dW1[j];
                    b1[j] -= scale * db1[j];
                    w2[j] -= scale * dW2[j];
                }
                b2 -= scale * db2;
            }
        }
    }

    public double predict(long key) {
        double x = ((double) key - inputMin) * inputScale;
        double y = b2;
        for (int j = 0; j < hiddenSize; j++) {
            double z = w1[j] * x + b1[j];
            if (z > 0.0) {
                y += w2[j] * z;
            }
        }
        return y * outputScale;
    }

    public int hiddenSize() {
        return hiddenSize;
    }

    public long estimatedMemoryBytes() {
        long arrayHeaders = 3L * 16L;
        long arrayPayload = 3L * 8L * hiddenSize;
        long scalars = 8L * 4L;
        long objectHeader = 16L;
        return arrayHeaders + arrayPayload + scalars + objectHeader;
    }
}
