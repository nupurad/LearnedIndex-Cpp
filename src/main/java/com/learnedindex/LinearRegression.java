package com.learnedindex;

public final class LinearRegression {

    private final double slope;
    private final double intercept;
    private final long sampleCount;

    private LinearRegression(double slope, double intercept, long sampleCount) {
        this.slope = slope;
        this.intercept = intercept;
        this.sampleCount = sampleCount;
    }

    public static LinearRegression fit(long[] xs, long[] ys) {
        if (xs.length != ys.length) {
            throw new IllegalArgumentException(
                    "xs and ys must have equal length, got " + xs.length + " vs " + ys.length);
        }
        return fitInternal(xs, ys, null, 0, xs.length);
    }

    public static LinearRegression fit(long[] xs, int[] ys) {
        if (xs.length != ys.length) {
            throw new IllegalArgumentException(
                    "xs and ys must have equal length, got " + xs.length + " vs " + ys.length);
        }
        return fitInternal(xs, null, ys, 0, xs.length);
    }

    public static LinearRegression fitSlice(long[] xs, int from, int to) {
        if (from < 0 || to > xs.length || from > to) {
            throw new IllegalArgumentException(
                    "Invalid slice [" + from + "," + to + ") for length " + xs.length);
        }
        return fitInternal(xs, null, null, from, to);
    }

    private static LinearRegression fitInternal(
            long[] xs, long[] ysLong, int[] ysInt, int from, int to) {

        final int n = to - from;

        if (n == 0) {
            return new LinearRegression(0.0, 0.0, 0);
        }

        if (n == 1) {
            double y = readY(ysLong, ysInt, from, 0);
            return new LinearRegression(0.0, y, 1);
        }

        double meanX = 0.0;
        double meanY = 0.0;
        for (int i = 0; i < n; i++) {
            double x = (double) xs[from + i];
            double y = readY(ysLong, ysInt, from, i);
            meanX += (x - meanX) / (i + 1);
            meanY += (y - meanY) / (i + 1);
        }

        double sumXX = 0.0;
        double sumXY = 0.0;
        for (int i = 0; i < n; i++) {
            double dx = (double) xs[from + i] - meanX;
            double dy = readY(ysLong, ysInt, from, i) - meanY;
            sumXX += dx * dx;
            sumXY += dx * dy;
        }

        if (sumXX == 0.0) {
            return new LinearRegression(0.0, meanY, n);
        }

        double slope = sumXY / sumXX;
        double intercept = meanY - slope * meanX;
        return new LinearRegression(slope, intercept, n);
    }

    private static double readY(long[] ysLong, int[] ysInt, int from, int i) {
        if (ysLong != null) {
            return (double) ysLong[from + i];
        }
        if (ysInt != null) {
            return (double) ysInt[from + i];
        }
        return (double) (from + i);
    }

    public double predict(long x) {
        return slope * (double) x + intercept;
    }

    public double slope() {
        return slope;
    }

    public double intercept() {
        return intercept;
    }

    public long sampleCount() {
        return sampleCount;
    }

    @Override
    public String toString() {
        return String.format(
                "LinearRegression{slope=%g, intercept=%g, n=%d}",
                slope, intercept, sampleCount);
    }
}
