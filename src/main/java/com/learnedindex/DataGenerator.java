package com.learnedindex;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Random;

public final class DataGenerator {

    private DataGenerator() { }

    public static long[] sequential(int n, long start) {
        long[] out = new long[n];
        for (int i = 0; i < n; i++) {
            out[i] = start + i;
        }
        return out;
    }

    public static long[] uniform(int n, long min, long max, long seed) {
        if (max <= min) {
            throw new IllegalArgumentException(
                    "max must be > min, got [" + min + "," + max + ")");
        }
        Random rng = new Random(seed);
        long range = max - min;
        long[] raw = new long[n];
        for (int i = 0; i < n; i++) {
            long r = Math.floorMod(rng.nextLong(), range);
            raw[i] = min + r;
        }
        return sortAndDedupe(raw);
    }

    public static long[] lognormal(int n, double mu, double sigma, long seed) {
        Random rng = new Random(seed);
        long[] raw = new long[n];
        for (int i = 0; i < n; i++) {
            double normalSample = rng.nextGaussian();
            double lognormalSample = Math.exp(mu + sigma * normalSample);
            double scaled = lognormalSample * 1e9;
            if (scaled > Long.MAX_VALUE) scaled = Long.MAX_VALUE;
            if (scaled < 0) scaled = 0;
            raw[i] = (long) scaled;
        }
        return sortAndDedupe(raw);
    }

    public static long[] sortAndDedupe(long[] raw) {
        Arrays.sort(raw);
        int write = 0;
        for (int i = 0; i < raw.length; i++) {
            if (write == 0 || raw[i] != raw[write - 1]) {
                raw[write++] = raw[i];
            }
        }
        if (write == raw.length) {
            return raw;
        }
        return Arrays.copyOf(raw, write);
    }

    public static long[] sampleQueries(long[] keys, int numQueries, long seed) {
        Random rng = new Random(seed);
        long[] out = new long[numQueries];
        for (int i = 0; i < numQueries; i++) {
            int idx = rng.nextInt(keys.length);
            out[i] = keys[idx];
        }
        return out;
    }

    public static long[] sampleQueriesWithMisses(
            long[] keys, int numQueries, double missRate, long seed) {
        if (missRate < 0 || missRate > 1) {
            throw new IllegalArgumentException(
                    "missRate must be in [0,1], got " + missRate);
        }
        Random rng = new Random(seed);
        long[] out = new long[numQueries];
        HashSet<Long> known = new HashSet<>(keys.length * 2);
        for (long k : keys) known.add(k);

        for (int i = 0; i < numQueries; i++) {
            if (rng.nextDouble() < missRate) {
                long candidate;
                int tries = 0;
                do {
                    int idx = rng.nextInt(keys.length);
                    candidate = keys[idx] + (rng.nextInt(7) * 2 + 1);
                    tries++;
                } while (known.contains(candidate) && tries < 8);
                out[i] = candidate;
            } else {
                int idx = rng.nextInt(keys.length);
                out[i] = keys[idx];
            }
        }
        return out;
    }
}
